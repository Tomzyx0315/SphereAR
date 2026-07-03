import inspect
import math
import os
import sys
import time
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch


def _identity_compile(fn=None, *args, **kwargs):
    if fn is None:
        return lambda inner_fn: inner_fn
    return fn


if "--compile-model" not in sys.argv:
    torch.compile = _identity_compile

import torch.distributed as dist
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from SphereAR.dataset import build_dataset
from SphereAR.model import create_model, get_model_args
from SphereAR.utils import create_logger, requires_grad, update_ema
from distill_imf.distiller import SphereARMeanFlowTrainer, unwrap_model
from distill_imf.heads import MeanFlowHead


def init_distributed_mode(args):
    args.rank = int(os.environ["RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])
    args.gpu = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        world_size=args.world_size,
        rank=args.rank,
        device_id=device,
    )
    dist.barrier()
    return device


def autocast_context(dtype):
    if dtype is None:
        return nullcontext()
    return torch.amp.autocast("cuda", dtype=dtype)


def get_orig_model(model):
    model = unwrap_model(model)
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def ddp_sync_context(modules, sync_gradients):
    stack = ExitStack()
    if not sync_gradients:
        for module in modules:
            if module is not None and hasattr(module, "no_sync"):
                stack.enter_context(module.no_sync())
    return stack


def load_vae_weights(model, vae_ckpt, logger):
    if not vae_ckpt:
        raise ValueError("--vae-ckpt is required for from-scratch iMF training.")

    checkpoint = torch.load(vae_ckpt, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            state = checkpoint["model"]
        elif "ema" in checkpoint:
            state = checkpoint["ema"]
        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        else:
            state = checkpoint
    else:
        state = checkpoint

    vae_state = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod.") :]
        if key.startswith("vae."):
            vae_state[key[len("vae.") :]] = value

    if not vae_state:
        vae_state = state

    result = model.vae.load_state_dict(vae_state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(
            f"Cannot load VAE weights from {vae_ckpt}; "
            f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    model.freeze_vae()
    logger.info(f"Loaded frozen VAE weights from {vae_ckpt}")


def freeze_unused_modules(model):
    model.freeze_vae()
    if hasattr(model, "head"):
        requires_grad(model.head, False)


def create_optimizer(model, weight_decay, learning_rate, betas, logger):
    def is_decay_param(name, param, no_decay_keys):
        for key in no_decay_keys:
            if key in name:
                return False
        if param.dim() < 2:
            return False
        return True

    param_dict = {name: p for name, p in model.named_parameters() if p.requires_grad}
    no_decay_keys = (
        model.non_decay_keys() if hasattr(model, "non_decay_keys") else []
    )
    decay_params = [
        p for name, p in param_dict.items() if is_decay_param(name, p, no_decay_keys)
    ]
    nodecay_params = [
        p
        for name, p in param_dict.items()
        if not is_decay_param(name, p, no_decay_keys)
    ]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    logger.info(
        f"num decayed parameter tensors: {len(decay_params)}, "
        f"with {sum(p.numel() for p in decay_params):,} parameters"
    )
    logger.info(
        f"num non-decayed parameter tensors: {len(nodecay_params)}, "
        f"with {sum(p.numel() for p in nodecay_params):,} parameters"
    )
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    extra_args = dict(fused=True) if fused_available else dict()
    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=betas, **extra_args
    )
    logger.info(f"using fused AdamW: {fused_available}")
    return optimizer


def adjust_learning_rate(args, cur_steps, optimizer):
    warmup_steps = args.warmup_steps
    if warmup_steps <= 0 and args.warmup_epochs > 0:
        warmup_steps = int(args.warmup_epochs * args.steps_per_epoch)
    if warmup_steps > 0 and cur_steps < warmup_steps:
        lr = args.lr * float(cur_steps) / float(warmup_steps)
    else:
        lr = args.lr
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


def sample_position_indices(seq_len, sample_size, device):
    if sample_size <= 0 or sample_size >= seq_len:
        return None
    return torch.randperm(seq_len, device=device)[:sample_size].sort().values


def save_image_grid(images, path):
    count = len(images)
    if count == 0:
        return
    height, width = images[0].shape[:2]
    cols = math.ceil(count**0.5)
    rows = math.ceil(count / cols)
    grid = Image.new("RGB", (cols * width, rows * height))
    for idx, image in enumerate(images):
        row, col = divmod(idx, cols)
        grid.paste(Image.fromarray(image), (col * width, row * height))
    grid.save(path)


@torch.no_grad()
def save_preview_samples(args, trainer, step, device, ptdtype, logger):
    if args.preview_every <= 0 or args.preview_num <= 0:
        return
    preview_dir = args.preview_dir or os.path.join(args.results_dir, "previews")
    step_dir = os.path.join(preview_dir, f"step_{step:07d}")
    os.makedirs(step_dir, exist_ok=True)

    model_was_training = trainer.model.training
    head_was_training = trainer.meanflow_head.training
    trainer.eval()

    saved_images = []
    preview_batch_size = args.preview_batch_size
    if preview_batch_size <= 0:
        preview_batch_size = args.preview_num
    try:
        with torch.random.fork_rng(devices=[args.gpu]):
            torch.manual_seed(args.preview_seed + step)
            image_idx = 0
            remaining = args.preview_num
            while remaining > 0:
                current_batch = min(preview_batch_size, remaining)
                class_id = torch.randint(
                    0, args.num_classes, (current_batch,), device=device
                )
                with autocast_context(ptdtype):
                    latents = trainer.generate_latents_autoregressive(
                        class_id, num_steps=args.num_sampling_steps
                    )
                    samples = trainer.decode_latents(latents)
                samples = (
                    torch.clamp(127.5 * samples + 128.0, 0, 255)
                    .permute(0, 2, 3, 1)
                    .to("cpu", dtype=torch.uint8)
                    .numpy()
                )
                for sample in samples:
                    Image.fromarray(sample).save(
                        os.path.join(step_dir, f"{image_idx:03d}.png")
                    )
                    saved_images.append(sample)
                    image_idx += 1
                remaining -= current_batch
        save_image_grid(saved_images, os.path.join(step_dir, "grid.png"))
        logger.info(f"Saved {len(saved_images)} preview samples to {step_dir}")
    finally:
        trainer.model.train(model_was_training)
        trainer.meanflow_head.train(head_was_training)
        trainer.model.vae.eval()


def save_checkpoint(args, epoch, step, trainer, ema_trainer, optimizer, logger):
    os.makedirs(args.results_dir, exist_ok=True)
    raw_trainer = get_orig_model(trainer)
    checkpoint = {
        "model": raw_trainer.model.state_dict(),
        "meanflow_head": raw_trainer.meanflow_head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "args": args,
    }
    if ema_trainer is not None:
        checkpoint["ema_model"] = ema_trainer.model.state_dict()
        checkpoint["ema_meanflow_head"] = ema_trainer.meanflow_head.state_dict()
    path = os.path.join(args.results_dir, "last.pt")
    previous_path = os.path.join(args.results_dir, "prev.pt")
    if os.path.exists(path):
        os.replace(path, previous_path)
    torch.save(checkpoint, path)
    if args.keep_freq > 0 and epoch > 0 and epoch % args.keep_freq == 0:
        torch.save(checkpoint, os.path.join(args.results_dir, f"epoch_{epoch}.pt"))
    logger.info(f"Saved iMF checkpoint to {path}")


def load_resume(args, trainer, ema_trainer, optimizer, logger):
    if not args.resume:
        return 0, 0
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
    raw_trainer = get_orig_model(trainer)
    raw_trainer.model.load_state_dict(checkpoint["model"], strict=True)
    raw_trainer.meanflow_head.load_state_dict(
        checkpoint["meanflow_head"], strict=True
    )
    if ema_trainer is not None:
        ema_model_state = checkpoint.get("ema_model", checkpoint["model"])
        ema_head_state = checkpoint.get(
            "ema_meanflow_head", checkpoint["meanflow_head"]
        )
        ema_trainer.model.load_state_dict(ema_model_state, strict=True)
        ema_trainer.meanflow_head.load_state_dict(ema_head_state, strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    logger.info(f"Resumed iMF training from {args.resume}.")
    return checkpoint["epoch"], checkpoint["step"]


def update_running(running, running_counts, values):
    for key, value in values.items():
        if torch.is_tensor(value):
            value = value.detach().float().item()
        running[key] = running.get(key, 0.0) + float(value)
        running_counts[key] = running_counts.get(key, 0) + 1


def reduce_running(running, running_counts, device):
    reduced = {}
    for key in sorted(running):
        stats = torch.tensor(
            [running[key], running_counts[key]], device=device, dtype=torch.float32
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        reduced[key] = (stats[0] / stats[1].clamp_min(1.0)).item()
    return reduced


def write_tensorboard(writer, values, step):
    if writer is None:
        return
    for key, value in values.items():
        writer.add_scalar(f"train/{key}", value, step)


def build_trainer(args, device, logger):
    model = create_model(args, device)
    load_vae_weights(model, args.vae_ckpt, logger)
    freeze_unused_modules(model)

    meanflow_head = MeanFlowHead(model.head).to(device)
    trainer = SphereARMeanFlowTrainer(
        model=model,
        meanflow_head=meanflow_head,
        t_min=args.imf_t_min,
        t_max=args.imf_t_max,
        time_sampler=args.time_sampler,
        time_logit_mean=args.time_logit_mean,
        time_logit_std=args.time_logit_std,
        data_proportion=args.data_proportion,
        cfg_omega_max=args.cfg_omega_max,
        cfg_beta=args.cfg_beta,
        class_dropout_prob=args.class_dropout_prob,
        norm_p=args.norm_p,
        norm_eps=args.norm_eps,
        sample_omega=args.sample_omega,
        sample_t_min=args.sample_t_min,
        sample_t_max=args.sample_t_max,
    ).to(device)
    freeze_unused_modules(trainer.model)
    return trainer


def main(args):
    assert torch.cuda.is_available(), "iMF training requires CUDA."
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = init_distributed_mode(args)
    rank = dist.get_rank()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)

    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)
        logger = create_logger(args.results_dir)
        logger.info(f"Experiment directory created at {args.results_dir}")
    else:
        logger = create_logger(None)
    logger.info(args)
    logger.info(f"torch.compile enabled: {args.compile_model}")

    if not (0.0 <= args.imf_t_min < args.imf_t_max <= 1.0):
        raise ValueError("--imf-t-min/max must satisfy 0 <= min < max <= 1.")
    if not (0.0 <= args.data_proportion <= 1.0):
        raise ValueError("--data-proportion must be in [0, 1].")
    if args.cfg_omega_max < 1.0:
        raise ValueError("--cfg-omega-max must be >= 1.")
    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1.")
    if args.global_batch_size % (dist.get_world_size() * args.grad_accum_steps) != 0:
        raise ValueError(
            "--global-batch-size must be divisible by world_size * grad_accum_steps."
        )

    trainer = build_trainer(args, device, logger)
    logger.info(trainer)
    trainable_params = sum(p.numel() for p in trainer.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.parameters())
    logger.info(f"Trainable Parameters: {trainable_params:,}")
    logger.info(f"Total Trainer Parameters: {total_params:,}")

    optimizer = create_optimizer(
        trainer,
        args.weight_decay,
        args.lr,
        (args.beta1, args.beta2),
        logger,
    )

    ema_trainer = None
    if args.ema > 0:
        ema_trainer = deepcopy(trainer).to(device)
        requires_grad(ema_trainer, False)
        ema_trainer.eval()
        logger.info(
            "EMA Parameters: "
            f"{sum(p.numel() for p in ema_trainer.parameters()):,}"
        )

    start_epoch, train_steps = load_resume(args, trainer, ema_trainer, optimizer, logger)
    if not args.resume and ema_trainer is not None:
        update_ema(ema_trainer, trainer, decay=0.0)

    if args.compile_model:
        logger.info("compiling iMF trainer... (may take several minutes)")
        trainer = torch.compile(trainer)

    trainer = DDP(trainer.to(device), device_ids=[args.gpu])
    trainer.train()
    get_orig_model(trainer).model.vae.eval()

    dataset = build_dataset(args)
    sampler = DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=args.global_seed,
    )
    per_gpu_batch = args.global_batch_size // (
        dist.get_world_size() * args.grad_accum_steps
    )
    loader = DataLoader(
        dataset,
        batch_size=per_gpu_batch,
        sampler=sampler,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    steps_per_epoch = int(len(dataset) / args.global_batch_size)
    args.steps_per_epoch = steps_per_epoch
    max_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    logger.info(f"Dataset contains {len(dataset):,} images ({args.data_path})")
    if args.data_path.endswith(".tar"):
        logger.info(f"Dataset index path: {args.data_index_path or args.data_path + '.index'}")
    logger.info(
        f"Effective global batch size: {args.global_batch_size}; "
        f"per-GPU microbatch: {per_gpu_batch}; "
        f"gradient accumulation steps: {args.grad_accum_steps}"
    )
    logger.info(f"Training iMF for up to {max_steps} optimizer steps")

    ptdtype = None if args.mixed_precision == "none" else torch.bfloat16
    writer = SummaryWriter(log_dir=args.results_dir) if rank == 0 else None
    running = {}
    running_counts = {}
    log_count = 0
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        dataset.set_aug_ratio(1.0)
        loader_iter = iter(loader)

        completed_steps_in_epoch = max(0, train_steps - epoch * steps_per_epoch)
        completed_steps_in_epoch = min(completed_steps_in_epoch, steps_per_epoch)
        if completed_steps_in_epoch > 0:
            skip_microbatches = completed_steps_in_epoch * args.grad_accum_steps
            for _ in range(skip_microbatches):
                try:
                    next(loader_iter)
                except StopIteration:
                    break
            logger.info(
                f"Skipped {skip_microbatches} microbatches in epoch {epoch} "
                f"after resuming at optimizer step {train_steps}."
            )

        epoch_steps = completed_steps_in_epoch
        while epoch_steps < steps_per_epoch:
            if train_steps >= max_steps:
                break

            microbatches = []
            for _ in range(args.grad_accum_steps):
                try:
                    microbatches.append(next(loader_iter))
                except StopIteration:
                    break
            if len(microbatches) < args.grad_accum_steps:
                break

            trainer.train()
            raw_trainer = get_orig_model(trainer)
            raw_trainer.model.vae.eval()
            optimizer.zero_grad(set_to_none=True)
            step_logs = {}
            accum_scale = 1.0 / args.grad_accum_steps

            for accum_idx, (images, classes) in enumerate(microbatches):
                sync_gradients = accum_idx == args.grad_accum_steps - 1
                with ddp_sync_context([trainer], sync_gradients):
                    images = images.to(device, non_blocking=True).contiguous(
                        memory_format=torch.channels_last
                    )
                    classes = classes.to(device, non_blocking=True)
                    position_indices = sample_position_indices(
                        raw_trainer.model.h * raw_trainer.model.w,
                        args.token_sample_size,
                        device,
                    )
                    with autocast_context(ptdtype):
                        loss, loss_logs = trainer(
                            images, classes, position_indices=position_indices
                        )
                    (loss * accum_scale).backward()
                    micro_logs = {"imf_loss": loss.detach(), **loss_logs}
                    for key, value in micro_logs.items():
                        if torch.is_tensor(value):
                            value = value.detach().float().item()
                        step_logs[key] = step_logs.get(key, 0.0) + float(value)

            if args.max_grad_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainer.parameters(), args.max_grad_norm
                )
            else:
                grad_norm = torch.tensor(0.0, device=device)
            cur_lr = adjust_learning_rate(args, train_steps, optimizer)
            optimizer.step()

            if ema_trainer is not None:
                update_ema(ema_trainer, get_orig_model(trainer), decay=args.ema)
                ema_trainer.model.vae.eval()

            logs = {
                key: value / args.grad_accum_steps for key, value in step_logs.items()
            }
            logs["lr"] = cur_lr
            logs["grad_norm"] = grad_norm.detach().float().item()
            update_running(running, running_counts, logs)
            log_count += 1
            train_steps += 1
            epoch_steps += 1

            if train_steps % args.log_every == 0:
                torch.cuda.synchronize()
                elapsed = time.time() - start_time
                reduced = reduce_running(running, running_counts, device)
                reduced["steps_per_sec"] = log_count / max(elapsed, 1e-6)
                logger.info(
                    f"(step={train_steps:07d}) "
                    + ", ".join(f"{key}: {value:.4f}" for key, value in reduced.items())
                )
                if rank == 0:
                    write_tensorboard(writer, reduced, train_steps)
                running = {}
                running_counts = {}
                log_count = 0
                start_time = time.time()

            if (
                rank == 0
                and args.ckpt_every > 0
                and train_steps % args.ckpt_every == 0
            ):
                save_checkpoint(
                    args,
                    epoch,
                    train_steps,
                    trainer,
                    ema_trainer,
                    optimizer,
                    logger,
                )

            if args.preview_every > 0 and train_steps % args.preview_every == 0:
                dist.barrier()
                if rank == 0:
                    preview_trainer = ema_trainer or get_orig_model(trainer)
                    save_preview_samples(
                        args, preview_trainer, train_steps, device, ptdtype, logger
                    )
                dist.barrier()

        save_epoch = epoch + 1 if epoch_steps >= steps_per_epoch else epoch
        if rank == 0:
            save_checkpoint(
                args,
                save_epoch,
                train_steps,
                trainer,
                ema_trainer,
                optimizer,
                logger,
            )
        dist.barrier()
        if train_steps >= max_steps:
            break

    if writer is not None:
        writer.close()
    logger.info("Improved MeanFlow training done.")
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = get_model_args()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--data-index-path", type=str, default="")
    parser.add_argument("--vae-ckpt", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="imf_results")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument(
        "--compile-model",
        action="store_true",
        help="Keep SphereAR torch.compile decorators active during iMF training.",
    )
    parser.add_argument("--epochs", type=int, default=640)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--global-batch-size", type=int, default=1024)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--global-seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--max-grad-norm", type=float, default=0.0)
    parser.add_argument("--ema", type=float, default=0.9999)
    parser.add_argument("--token-sample-size", type=int, default=-1)
    parser.add_argument(
        "--time-sampler",
        type=str,
        default="logit-normal",
        choices=["uniform", "logit-normal"],
    )
    parser.add_argument("--time-logit-mean", type=float, default=-0.4)
    parser.add_argument("--time-logit-std", type=float, default=1.0)
    parser.add_argument("--imf-t-min", type=float, default=0.0)
    parser.add_argument("--imf-t-max", type=float, default=1.0)
    parser.add_argument("--data-proportion", type=float, default=0.5)
    parser.add_argument("--cfg-omega-max", type=float, default=8.0)
    parser.add_argument("--cfg-beta", type=float, default=1.0)
    parser.add_argument("--class-dropout-prob", type=float, default=0.1)
    parser.add_argument("--norm-p", type=float, default=1.0)
    parser.add_argument("--norm-eps", type=float, default=0.01)
    parser.add_argument("--sample-omega", type=float, default=7.5)
    parser.add_argument("--sample-t-min", type=float, default=0.4)
    parser.add_argument("--sample-t-max", type=float, default=0.65)
    parser.add_argument("--num-sampling-steps", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--keep-freq", type=int, default=20)
    parser.add_argument("--preview-every", type=int, default=-1)
    parser.add_argument("--preview-num", type=int, default=16)
    parser.add_argument("--preview-batch-size", type=int, default=8)
    parser.add_argument("--preview-dir", type=str, default="")
    parser.add_argument("--preview-seed", type=int, default=1234)
    parser.add_argument(
        "--mixed-precision", type=str, default="bf16", choices=["none", "bf16"]
    )
    main(parser.parse_args())
