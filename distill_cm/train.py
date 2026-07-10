import inspect
import math
import os
import sys
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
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

from SphereAR.dataset import (
    ImageNetTarDataset,
    build_dataset,
    center_crop_arr,
    numpy_seed,
    random_crop_arr,
)
from SphereAR.model import create_model, get_model_args
from SphereAR.utils import create_logger, requires_grad
from distill_cm.distiller import SphereARSCMDistiller, unwrap_model
from distill_cm.heads import AdaptiveWeighting, LinearFlowConsistencyHead, SCMModules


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


def ddp_sync_context(modules, sync_gradients):
    stack = ExitStack()
    if not sync_gradients:
        for module in modules:
            if module is not None and hasattr(module, "no_sync"):
                stack.enter_context(module.no_sync())
    return stack


def load_teacher(args, device, logger):
    teacher = create_model(args, device)
    checkpoint = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    if "ema" in checkpoint and not args.teacher_no_ema:
        state = checkpoint["ema"]
        logger.info("Loaded teacher EMA weights.")
    elif "model" in checkpoint:
        state = checkpoint["model"]
        logger.info("Loaded teacher model weights.")
    else:
        raise ValueError(f"Cannot find model weights in {args.teacher_ckpt}")
    teacher.load_state_dict(state, strict=True)
    teacher.eval()
    requires_grad(teacher, False)
    teacher.vae.eval()
    teacher.head.eval()
    return teacher


def create_optimizer(named_params, lr, weight_decay, betas, eps, logger):
    def is_decay_param(name, param):
        if param.dim() < 2:
            return False
        if name.endswith(".bias"):
            return False
        return True

    param_dict = {name: param for name, param in named_params if param.requires_grad}
    decay_params = [
        param for name, param in param_dict.items() if is_decay_param(name, param)
    ]
    nodecay_params = [
        param for name, param in param_dict.items() if not is_decay_param(name, param)
    ]
    optim_groups = []
    if decay_params:
        optim_groups.append({"params": decay_params, "weight_decay": weight_decay})
    if nodecay_params:
        optim_groups.append({"params": nodecay_params, "weight_decay": 0.0})
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    extra_args = dict(fused=True) if fused_available else {}
    logger.info(
        f"optimizer params: decay_tensors={len(decay_params)}, "
        f"nodecay_tensors={len(nodecay_params)}, fused={fused_available}, eps={eps}"
    )
    return torch.optim.AdamW(optim_groups, lr=lr, betas=betas, eps=eps, **extra_args)


def adjust_learning_rate(args, cur_steps, total_steps, optimizer):
    if cur_steps < args.warmup_steps and args.warmup_steps > 0:
        lr = args.lr * cur_steps / args.warmup_steps
    elif (
        args.decay_start > 0
        and cur_steps >= args.decay_start
        and args.decay_start < total_steps
    ):
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (
            1.0
            + math.cos(
                math.pi
                * (cur_steps - args.decay_start)
                / max(total_steps - args.decay_start, 1e-8)
            )
        )
    else:
        lr = args.lr
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


@torch.no_grad()
def update_target_head(target_head, online_head, decay):
    for target, source in zip(target_head.parameters(), online_head.parameters()):
        target.lerp_(source, 1.0 - decay)
    for target, source in zip(target_head.buffers(), online_head.buffers()):
        target.copy_(source)


def sample_position_indices(seq_len, sample_size, device):
    if sample_size <= 0 or sample_size >= seq_len:
        return None
    return torch.randperm(seq_len, device=device)[:sample_size].sort().values


class SCMPreprocessDataset:
    """SphereAR dataset wrapper with sCM-compatible flip control."""

    def __init__(self, dataset, allow_horizontal_flip=False):
        self.dataset = dataset
        self.allow_horizontal_flip = allow_horizontal_flip

    def set_epoch(self, epoch):
        self.dataset.set_epoch(epoch)

    def set_aug_ratio(self, aug_ratio):
        self.dataset.set_aug_ratio(aug_ratio)

    def __len__(self):
        return len(self.dataset)

    def crop_and_flip(self, image):
        is_aug = np.random.rand() < self.dataset.aug_ratio
        if not is_aug:
            image = center_crop_arr(image, self.dataset.resolution)
        else:
            image = random_crop_arr(image, self.dataset.resolution)

        arr = np.asarray(image)
        if self.allow_horizontal_flip and int(np.random.randint(0, 2)) == 1:
            arr = arr[:, ::-1, :].copy()
        return arr.transpose(2, 0, 1)

    def __getitem__(self, idx):
        with numpy_seed(self.dataset.seed, self.dataset.epoch, idx):
            image, label = self.dataset.raw_dataset[idx]
            samples = self.crop_and_flip(image)
            samples = (samples.astype(np.float32) / 255.0 - 0.5) * 2.0
            return torch.from_numpy(samples).float(), torch.tensor(label).long()


def grad_norm(parameters, device):
    norms = [
        param.grad.detach().float().norm(2)
        for param in parameters
        if param.grad is not None
    ]
    if not norms:
        return torch.tensor(0.0, device=device)
    return torch.norm(torch.stack(norms), 2)


def save_image_grid(images, path):
    if not images:
        return
    height, width = images[0].shape[:2]
    cols = math.ceil(len(images) ** 0.5)
    rows = math.ceil(len(images) / cols)
    grid = Image.new("RGB", (cols * width, rows * height))
    for idx, image in enumerate(images):
        row, col = divmod(idx, cols)
        grid.paste(Image.fromarray(image), (col * width, row * height))
    grid.save(path)


@torch.no_grad()
def save_preview_samples(args, distiller, step, device, ptdtype, logger):
    if args.preview_every <= 0 or args.preview_num <= 0:
        return
    preview_dir = args.preview_dir or os.path.join(args.results_dir, "previews")
    step_dir = os.path.join(preview_dir, f"step_{step:07d}")
    os.makedirs(step_dir, exist_ok=True)

    scm_modules = unwrap_model(distiller.scm_modules)
    was_training = scm_modules.training
    scm_modules.eval()
    distiller.teacher.eval()

    saved_images = []
    batch_size = args.preview_batch_size if args.preview_batch_size > 0 else args.preview_num
    try:
        with torch.random.fork_rng(devices=[args.gpu]):
            torch.manual_seed(args.preview_seed + step)
            image_idx = 0
            remaining = args.preview_num
            while remaining > 0:
                current = min(batch_size, remaining)
                class_id = torch.randint(0, args.num_classes, (current,), device=device)
                with autocast_context(ptdtype):
                    latents = distiller.generate_latents_autoregressive(
                        class_id,
                        cfg_scale=args.preview_cfg_scale,
                        cfg_schedule=args.preview_cfg_schedule,
                        sampling_steps=args.preview_sampling_steps,
                        mid_t=args.preview_mid_t,
                    )
                    samples = distiller.decode_latents(latents)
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
                remaining -= current
        save_image_grid(saved_images, os.path.join(step_dir, "grid.png"))
        logger.info(f"Saved {len(saved_images)} preview samples to {step_dir}")
    finally:
        scm_modules.train(was_training)


def save_checkpoint(args, epoch, step, scm_modules, target_head, optimizer, logger):
    os.makedirs(args.results_dir, exist_ok=True)
    raw_modules = unwrap_model(scm_modules)
    checkpoint = {
        "scm_head": raw_modules.head.state_dict(),
        "weighting": raw_modules.weighting.state_dict(),
        "target_head": target_head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "args": args,
    }
    path = os.path.join(args.results_dir, "last.pt")
    previous_path = os.path.join(args.results_dir, "prev.pt")
    if os.path.exists(path):
        os.replace(path, previous_path)
    torch.save(checkpoint, path)
    if args.keep_freq > 0 and epoch > 0 and epoch % args.keep_freq == 0:
        torch.save(checkpoint, os.path.join(args.results_dir, f"epoch_{epoch}.pt"))
    logger.info(f"Saved sCD checkpoint to {path}")


def checkpoint_arg(checkpoint, name, default):
    ckpt_args = checkpoint.get("args", None)
    if ckpt_args is not None and hasattr(ckpt_args, name):
        return getattr(ckpt_args, name)
    return default


def load_resume(args, scm_modules, target_head, optimizer, logger):
    if not args.resume:
        return 0, 0
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
    checkpoint_guidance_mode = checkpoint_arg(checkpoint, "guidance_mode", "flexible")
    if checkpoint_guidance_mode != args.guidance_mode:
        raise ValueError(
            "Cannot resume checkpoint with guidance_mode="
            f"{checkpoint_guidance_mode!r} using current guidance_mode="
            f"{args.guidance_mode!r}."
        )
    raw_modules = unwrap_model(scm_modules)
    raw_modules.head.load_state_dict(checkpoint["scm_head"], strict=True)
    raw_modules.weighting.load_state_dict(checkpoint["weighting"], strict=True)
    target_state = checkpoint.get("target_head", checkpoint["scm_head"])
    target_head.load_state_dict(target_state, strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    logger.info(f"Resumed sCD training from {args.resume}")
    return int(checkpoint["epoch"]), int(checkpoint["step"])


def update_running(running, counts, values):
    for key, value in values.items():
        if torch.is_tensor(value):
            value = value.detach().float().item()
        running[key] = running.get(key, 0.0) + float(value)
        counts[key] = counts.get(key, 0) + 1


def reduce_running(running, counts, device):
    reduced = {}
    for key in sorted(running):
        stats = torch.tensor(
            [running[key], counts[key]], device=device, dtype=torch.float32
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        reduced[key] = (stats[0] / stats[1].clamp_min(1.0)).item()
    return reduced


def write_tensorboard(writer, values, step, steps_per_sec, optimizer):
    if writer is None:
        return
    for key, value in values.items():
        writer.add_scalar(f"train/{key}", value, step)
    writer.add_scalar("train/steps_per_sec", steps_per_sec, step)
    writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
    writer.flush()


def build_modules(args, teacher, device):
    head = LinearFlowConsistencyHead(
        teacher.head,
        time_factor=args.head_time_factor,
        guidance_embedding_size=args.guidance_embedding_size,
        guidance_time_factor=args.guidance_time_factor,
        use_guidance_embedding=args.guidance_mode == "flexible",
        adaptive_double_norm=not args.no_adaptive_double_norm,
    ).to(device)
    weighting = AdaptiveWeighting(
        hidden_size=args.weight_hidden_size,
        embedding_size=args.weight_embedding_size,
        time_factor=args.weight_time_factor,
        log_weight_clamp=args.log_weight_clamp,
    ).to(device)
    modules = SCMModules(head, weighting).to(device)
    target_head = LinearFlowConsistencyHead(
        teacher.head,
        time_factor=args.head_time_factor,
        guidance_embedding_size=args.guidance_embedding_size,
        guidance_time_factor=args.guidance_time_factor,
        use_guidance_embedding=args.guidance_mode == "flexible",
        adaptive_double_norm=not args.no_adaptive_double_norm,
    ).to(device)
    target_head.load_state_dict(head.state_dict(), strict=True)
    requires_grad(target_head, False)
    target_head.eval()
    return modules, target_head


def prepare_data_index(args, rank, logger):
    if not args.data_path.endswith(".tar"):
        return
    if not args.data_index_path:
        args.data_index_path = os.path.join(args.results_dir, "data_index")
    logger.info(f"Using data index path: {args.data_index_path}")
    if rank == 0:
        ImageNetTarDataset(args.data_path, args.data_index_path)
    dist.barrier()


def main(args):
    assert torch.cuda.is_available(), "sCD distillation requires CUDA."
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
    logger.info("prefix mode: real (clean image latents only)")
    logger.info("student head init: random")
    logger.info(
        f"guidance mode: {args.guidance_mode}; "
        f"fixed guidance scale: {args.fixed_guidance_scale}"
    )
    logger.info(f"torch.compile enabled: {args.compile_model}")

    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1.")
    if args.global_batch_size % (dist.get_world_size() * args.grad_accum_steps) != 0:
        raise ValueError(
            "--global-batch-size must be divisible by world_size * grad_accum_steps."
        )
    if args.target_ema < 0.0 or args.target_ema >= 1.0:
        raise ValueError("--target-ema must be in [0, 1). Use 0 for exact stopgrad.")

    teacher = load_teacher(args, device, logger)
    scm_modules, target_head = build_modules(args, teacher, device)
    scm_named_params = list(scm_modules.named_parameters())
    optimizer = create_optimizer(
        scm_named_params,
        args.lr,
        args.weight_decay,
        (args.beta1, args.beta2),
        args.adam_eps,
        logger,
    )
    scm_modules = DDP(scm_modules, device_ids=[args.gpu])

    start_epoch, train_steps = load_resume(
        args, scm_modules, target_head, optimizer, logger
    )
    if not args.resume:
        update_target_head(target_head, unwrap_model(scm_modules).head, decay=0.0)

    trainable_params = sum(p.numel() for p in scm_modules.parameters() if p.requires_grad)
    logger.info(f"Trainable sCM parameters: {trainable_params:,}")
    logger.info(f"Frozen teacher parameters: {sum(p.numel() for p in teacher.parameters()):,}")

    prepare_data_index(args, rank, logger)
    dataset = SCMPreprocessDataset(
        build_dataset(args),
        allow_horizontal_flip=args.allow_horizontal_flip,
    )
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
    steps_per_epoch = max(1, len(loader) // args.grad_accum_steps)
    max_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    logger.info(f"Dataset contains {len(dataset):,} images ({args.data_path})")
    logger.info(
        f"Effective global batch size: {args.global_batch_size}; "
        f"per-GPU microbatch: {per_gpu_batch}; grad accumulation: {args.grad_accum_steps}; "
        f"steps/epoch: {steps_per_epoch}; max_steps: {max_steps}"
    )

    tb_writer = (
        SummaryWriter(log_dir=args.tensorboard_dir or os.path.join(args.results_dir, "tensorboard"))
        if rank == 0
        else None
    )
    distiller = SphereARSCMDistiller(
        teacher=teacher,
        scm_modules=scm_modules,
        target_head=target_head,
        cfg_scale=args.cfg_scale,
        cfg_schedule=args.cfg_schedule,
        guidance_mode=args.guidance_mode,
        fixed_guidance_scale=args.fixed_guidance_scale,
        train_guidance_min=args.train_guidance_min,
        train_guidance_max=args.train_guidance_max,
        proposal_mean=args.proposal_mean,
        proposal_std=args.proposal_std,
        t_min=args.scd_t_min,
        t_max=args.scd_t_max,
        prior_weighting=args.prior_weighting,
        tangent_norm=args.tangent_norm,
        tangent_norm_eps=args.tangent_norm_eps,
        tangent_clip=args.tangent_clip,
        tangent_warmup_steps=args.tangent_warmup_steps,
    )
    ptdtype = {"none": None, "bf16": torch.bfloat16}[args.mixed_precision]

    running = {}
    counts = {}
    log_count = 0
    start_time = time.time()
    logger.info("Training SphereAR sCD with real clean prefixes.")

    for epoch in range(start_epoch, args.epochs):
        if train_steps >= max_steps:
            break
        sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        dataset.set_aug_ratio(args.aug_ratio)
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
        while epoch_steps < steps_per_epoch and train_steps < max_steps:
            next_train_step = train_steps + 1
            should_log_step = args.log_every > 0 and next_train_step % args.log_every == 0
            microbatches = []
            for _ in range(args.grad_accum_steps):
                try:
                    microbatches.append(next(loader_iter))
                except StopIteration:
                    break
            if len(microbatches) < args.grad_accum_steps:
                break

            scm_modules.train()
            optimizer.zero_grad(set_to_none=True)
            step_logs = {}
            accum_scale = 1.0 / args.grad_accum_steps
            for accum_idx, (images, classes) in enumerate(microbatches):
                sync_gradients = accum_idx == args.grad_accum_steps - 1
                with ddp_sync_context([scm_modules], sync_gradients):
                    images = images.to(device, non_blocking=True).contiguous(
                        memory_format=torch.channels_last
                    )
                    classes = classes.to(device, non_blocking=True)
                    position_indices = sample_position_indices(
                        teacher.h * teacher.w,
                        args.token_sample_size,
                        device,
                    )
                    with autocast_context(ptdtype):
                        loss, logs = distiller.forward(
                            images,
                            classes,
                            position_indices=position_indices,
                            train_step=train_steps,
                            log_metrics=should_log_step,
                        )
                    (loss * accum_scale).backward()
                    for key, value in logs.items():
                        if torch.is_tensor(value):
                            value = value.detach().float()
                        step_logs[key] = step_logs.get(key, 0.0) + value

            params = [p for p in scm_modules.parameters() if p.requires_grad]
            if args.max_grad_norm > 0:
                clipped_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            else:
                clipped_norm = None
            if should_log_step:
                if clipped_norm is not None:
                    gnorm = clipped_norm.detach().float()
                else:
                    gnorm = grad_norm(params, device)
            cur_lr = adjust_learning_rate(args, train_steps, max_steps, optimizer)
            optimizer.step()
            update_target_head(
                target_head,
                unwrap_model(scm_modules).head,
                decay=args.target_ema,
            )

            step_logs = {
                key: value / args.grad_accum_steps for key, value in step_logs.items()
            }
            if should_log_step:
                step_logs["grad_norm"] = gnorm
                step_logs["lr"] = torch.tensor(cur_lr, device=device)
                update_running(running, counts, step_logs)
            log_count += 1
            train_steps += 1
            epoch_steps += 1

            if should_log_step:
                torch.cuda.synchronize()
                elapsed = time.time() - start_time
                steps_per_sec = log_count / max(elapsed, 1e-6)
                avg = reduce_running(running, counts, device)
                parts = ", ".join(f"{k}: {v:.4f}" for k, v in avg.items())
                logger.info(
                    f"(step={train_steps:07d}) {parts}, steps/s: {steps_per_sec:.2f}"
                )
                if rank == 0:
                    write_tensorboard(tb_writer, avg, train_steps, steps_per_sec, optimizer)
                running = {}
                counts = {}
                log_count = 0
                start_time = time.time()

            if rank == 0 and args.ckpt_every > 0 and train_steps % args.ckpt_every == 0:
                save_checkpoint(
                    args, epoch, train_steps, scm_modules, target_head, optimizer, logger
                )

            if args.preview_every > 0 and train_steps % args.preview_every == 0:
                dist.barrier()
                if rank == 0:
                    save_preview_samples(args, distiller, train_steps, device, ptdtype, logger)
                dist.barrier()

        save_epoch = epoch + 1 if epoch_steps >= steps_per_epoch else epoch
        if rank == 0:
            save_checkpoint(
                args,
                save_epoch,
                train_steps,
                scm_modules,
                target_head,
                optimizer,
                logger,
            )
        dist.barrier()

    if tb_writer is not None:
        tb_writer.close()
    logger.info("sCD distillation done.")
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = get_model_args()
    parser.add_argument("--teacher-ckpt", type=str, required=True)
    parser.add_argument("--teacher-no-ema", action="store_true")
    parser.add_argument(
        "--compile-model",
        action="store_true",
        help="Keep SphereAR torch.compile decorators active. Disabled by default.",
    )
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument(
        "--data-index-path",
        type=str,
        default="",
        help=(
            "Writable tar index file or directory. Defaults to "
            "<results-dir>/data_index for .tar datasets."
        ),
    )
    parser.add_argument("--results-dir", type=str, default="cm_results")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=200000)
    parser.add_argument("--global-batch-size", type=int, default=512)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--warmup-steps", type=int, default=20000)
    parser.add_argument("--decay-start", type=int, default=20000)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--adam-eps", type=float, default=1e-11)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--target-ema",
        type=float,
        default=0.0,
        help="EMA decay for the stopgrad target head; 0 matches same-step stopgrad.",
    )
    parser.add_argument("--scd-t-min", type=float, default=1e-4)
    parser.add_argument("--scd-t-max", type=float, default=1.0 - 1e-4)
    parser.add_argument(
        "--proposal-mean",
        type=float,
        default=-0.8,
        help="sCM sCD proposal mean for log(sigma_d * tan(angle)).",
    )
    parser.add_argument(
        "--proposal-std",
        type=float,
        default=1.6,
        help="sCM sCD proposal std for log(sigma_d * tan(angle)).",
    )
    parser.add_argument(
        "--prior-weighting",
        type=str,
        default="linear",
        choices=["linear", "none"],
        help="linear is the SphereAR-time counterpart of sCM's 1/(sigma_d tan t) prior.",
    )
    parser.add_argument(
        "--tangent-norm",
        type=str,
        default="normalize",
        choices=["normalize", "clip", "none"],
    )
    parser.add_argument("--tangent-norm-eps", type=float, default=0.1)
    parser.add_argument("--tangent-clip", type=float, default=1.0)
    parser.add_argument("--tangent-warmup-steps", type=int, default=10000)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument(
        "--cfg-schedule",
        type=str,
        default="linear",
        choices=["linear", "constant"],
    )
    parser.add_argument(
        "--guidance-mode",
        type=str,
        default="fixed",
        choices=["fixed", "flexible"],
        help="fixed removes student CFG embedding; flexible conditions the head on CFG scale.",
    )
    parser.add_argument(
        "--fixed-guidance-scale",
        type=float,
        default=2.0,
        help="Teacher CFG scale used when --guidance-mode fixed.",
    )
    parser.add_argument("--train-guidance-min", type=float, default=1.0)
    parser.add_argument("--train-guidance-max", type=float, default=2.0)
    parser.add_argument(
        "--aug-ratio",
        type=float,
        default=0.0,
        help="0.0 matches sCM ImageNet preprocessing: center crop and no random flip/crop.",
    )
    parser.add_argument(
        "--allow-horizontal-flip",
        action="store_true",
        help="Enable SphereAR's random horizontal flip. Disabled by default to match sCM ImageNet preprocessing.",
    )
    parser.add_argument(
        "--token-sample-size",
        type=int,
        default=0,
        help="Number of raster positions used per image per step; <=0 uses all positions.",
    )
    parser.add_argument("--head-time-factor", type=float, default=8.0)
    parser.add_argument("--guidance-embedding-size", type=int, default=256)
    parser.add_argument("--guidance-time-factor", type=float, default=8.0)
    parser.add_argument("--no-adaptive-double-norm", action="store_true")
    parser.add_argument("--weight-hidden-size", type=int, default=128)
    parser.add_argument("--weight-embedding-size", type=int, default=128)
    parser.add_argument("--weight-time-factor", type=float, default=1.0)
    parser.add_argument("--log-weight-clamp", type=float, default=10.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--keep-freq", type=int, default=10)
    parser.add_argument("--tensorboard-dir", type=str, default="")
    parser.add_argument(
        "--preview-every",
        type=int,
        default=1000,
        help="Save generated preview PNGs every N optimizer steps; <=0 disables previews.",
    )
    parser.add_argument("--preview-dir", type=str, default="")
    parser.add_argument("--preview-num", type=int, default=16)
    parser.add_argument("--preview-batch-size", type=int, default=16)
    parser.add_argument("--preview-seed", type=int, default=123)
    parser.add_argument("--preview-cfg-scale", type=float, default=2.0)
    parser.add_argument(
        "--preview-cfg-schedule",
        type=str,
        default="linear",
        choices=["linear", "constant"],
    )
    parser.add_argument("--preview-sampling-steps", type=int, default=2, choices=[1, 2])
    parser.add_argument("--preview-mid-t", type=float, default=0.33729546931572085)
    parser.add_argument(
        "--mixed-precision", type=str, default="bf16", choices=["none", "bf16"]
    )
    main(parser.parse_args())
