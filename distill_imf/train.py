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


AR_BACKBONE_MODULES = (
    "cls_embedding",
    "proj_in",
    "emb_norm",
    "layers",
    "norm",
    "pos_for_diff",
)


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


def ar_backbone_named_parameters(model):
    for module_name in AR_BACKBONE_MODULES:
        module = getattr(model, module_name)
        for name, param in module.named_parameters():
            yield f"model.{module_name}.{name}", param


def meanflow_named_parameters(trainer):
    for name, param in trainer.meanflow_head.named_parameters():
        yield f"meanflow_head.{name}", param


def validate_trainable_partition(trainer, named_param_groups):
    trainable = {
        id(param): name
        for name, param in trainer.named_parameters()
        if param.requires_grad
    }
    covered = {}
    duplicate = []
    for group_name, named_params in named_param_groups.items():
        for name, param in named_params:
            if not param.requires_grad:
                continue
            param_id = id(param)
            if param_id in covered:
                duplicate.append((name, group_name, covered[param_id][0]))
            covered[param_id] = (group_name, name)
    missing = [name for param_id, name in trainable.items() if param_id not in covered]
    if duplicate:
        details = ", ".join(
            f"{name} in {group_name} and {previous_group}"
            for name, group_name, previous_group in duplicate[:8]
        )
        raise ValueError(f"Optimizer parameter groups overlap: {details}")
    if missing:
        details = ", ".join(missing[:8])
        raise ValueError(f"Trainable parameters are not assigned to an optimizer: {details}")


def count_parameters(params):
    return sum(param.numel() for param in params if param.requires_grad)


def create_optimizer(named_params, weight_decay, learning_rate, betas, logger, label):
    def is_decay_param(name, param, no_decay_keys):
        for key in no_decay_keys:
            if key in name:
                return False
        if param.dim() < 2:
            return False
        return True

    param_dict = {name: p for name, p in named_params if p.requires_grad}
    if not param_dict:
        raise ValueError(f"No trainable parameters found for {label} optimizer.")
    no_decay_keys = ["model.proj_in", "model.cls_embedding"]
    decay_params = [
        p for name, p in param_dict.items() if is_decay_param(name, p, no_decay_keys)
    ]
    nodecay_params = [
        p
        for name, p in param_dict.items()
        if not is_decay_param(name, p, no_decay_keys)
    ]
    optim_groups = []
    if decay_params:
        optim_groups.append({"params": decay_params, "weight_decay": weight_decay})
    if nodecay_params:
        optim_groups.append({"params": nodecay_params, "weight_decay": 0.0})
    logger.info(
        f"{label}: num decayed parameter tensors: {len(decay_params)}, "
        f"with {sum(p.numel() for p in decay_params):,} parameters"
    )
    logger.info(
        f"{label}: num non-decayed parameter tensors: {len(nodecay_params)}, "
        f"with {sum(p.numel() for p in nodecay_params):,} parameters"
    )
    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    extra_args = dict(fused=True) if fused_available else dict()
    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=betas, **extra_args
    )
    logger.info(f"{label}: using fused AdamW: {fused_available}")
    return optimizer


def adjust_learning_rate(args, cur_steps, optimizer, base_lr):
    warmup_steps = args.warmup_steps
    if warmup_steps <= 0 and args.warmup_epochs > 0:
        warmup_steps = int(args.warmup_epochs * args.steps_per_epoch)
    if warmup_steps > 0 and cur_steps < warmup_steps:
        lr = base_lr * float(cur_steps) / float(warmup_steps)
    else:
        lr = base_lr
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


def compute_grad_norm(parameters, device):
    total = torch.zeros((), device=device)
    for param in parameters:
        if param.grad is None:
            continue
        param_norm = param.grad.detach().float().norm(2)
        total = total + param_norm.pow(2)
    return total.sqrt()


def tensor_rms(value):
    return value.detach().float().pow(2).mean().sqrt()


def selected_meanflow_param_stats(trainer):
    head = trainer.meanflow_head
    params = {
        "imf_u_final_weight": head.net.final_layer.linear.weight,
        "imf_u_final_bias": head.net.final_layer.linear.bias,
        "imf_v_final_weight": head.v_final_layer.linear.weight,
        "imf_v_final_bias": head.v_final_layer.linear.bias,
        "imf_u_adaln_weight": head.net.final_layer.ada_ln_modulation.weight,
        "imf_v_adaln_weight": head.v_final_layer.ada_ln_modulation.weight,
    }
    stats = {}
    for name, param in params.items():
        stats[f"{name}_param_rms"] = tensor_rms(param)
        if param.grad is None:
            stats[f"{name}_grad_rms"] = param.new_zeros(())
            stats[f"{name}_has_grad"] = param.new_zeros(())
        else:
            stats[f"{name}_grad_rms"] = tensor_rms(param.grad)
            stats[f"{name}_has_grad"] = param.new_ones(())
    return stats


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
                        class_id,
                        num_steps=args.preview_steps,
                        cfg_scale=args.preview_cfg,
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


def save_checkpoint(
    args,
    epoch,
    step,
    trainer,
    ema_trainer,
    optimizer_meanflow,
    optimizer_ar,
    logger,
    teacher_trainer=None,
):
    os.makedirs(args.results_dir, exist_ok=True)
    raw_trainer = get_orig_model(trainer)
    checkpoint = {
        "model": raw_trainer.model.state_dict(),
        "meanflow_head": raw_trainer.meanflow_head.state_dict(),
        "meanflow_head_config": raw_trainer.meanflow_head.config(),
        "optimizer_meanflow": optimizer_meanflow.state_dict(),
        "optimizer_ar": optimizer_ar.state_dict(),
        "epoch": epoch,
        "step": step,
        "args": args,
    }
    if ema_trainer is not None:
        checkpoint["ema_model"] = ema_trainer.model.state_dict()
        checkpoint["ema_meanflow_head"] = ema_trainer.meanflow_head.state_dict()
    if teacher_trainer is not None and teacher_trainer is not ema_trainer:
        checkpoint["teacher_model"] = teacher_trainer.model.state_dict()
        checkpoint["teacher_meanflow_head"] = (
            teacher_trainer.meanflow_head.state_dict()
        )
    path = os.path.join(args.results_dir, "last.pt")
    previous_path = os.path.join(args.results_dir, "prev.pt")
    if os.path.exists(path):
        os.replace(path, previous_path)
    torch.save(checkpoint, path)
    if args.keep_freq > 0 and epoch > 0 and epoch % args.keep_freq == 0:
        torch.save(checkpoint, os.path.join(args.results_dir, f"epoch_{epoch}.pt"))
    logger.info(f"Saved iMF checkpoint to {path}")


def load_resume(
    args, trainer, ema_trainer, optimizer_meanflow, optimizer_ar, logger,
    teacher_trainer=None,
):
    if not args.resume:
        return 0, 0
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
    required = ("optimizer_meanflow", "optimizer_ar", "epoch", "step")
    for key in required:
        if key not in checkpoint:
            raise KeyError(f"--resume checkpoint {args.resume} is missing {key}.")
    raw_trainer = get_orig_model(trainer)
    head_config = checkpoint.get("meanflow_head_config")
    if head_config is not None:
        raw_trainer.meanflow_head.set_config(head_config)
        if ema_trainer is not None:
            ema_trainer.meanflow_head.set_config(head_config)
        if teacher_trainer is not None and teacher_trainer is not ema_trainer:
            teacher_trainer.meanflow_head.set_config(head_config)
        for key, value in head_config.items():
            arg_name = f"imf_{key}"
            if hasattr(args, arg_name):
                setattr(args, arg_name, value)
        logger.info(f"Using MeanFlow head config from checkpoint: {head_config}")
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
    if teacher_trainer is not None and teacher_trainer is not ema_trainer:
        teacher_model_state = checkpoint.get("teacher_model", checkpoint["model"])
        teacher_head_state = checkpoint.get(
            "teacher_meanflow_head", checkpoint["meanflow_head"]
        )
        teacher_trainer.model.load_state_dict(teacher_model_state, strict=True)
        teacher_trainer.meanflow_head.load_state_dict(
            teacher_head_state, strict=True
        )
    optimizer_meanflow.load_state_dict(checkpoint["optimizer_meanflow"])
    optimizer_ar.load_state_dict(checkpoint["optimizer_ar"])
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

    meanflow_head = MeanFlowHead(
        model.head,
        t_time_factor=args.imf_t_time_factor,
        h_time_factor=args.imf_h_time_factor,
        adaln_mod_rms_clip=args.imf_adaln_mod_rms_clip,
    ).to(device)
    requires_grad(meanflow_head, True)
    trainer = SphereARMeanFlowTrainer(
        model=model,
        meanflow_head=meanflow_head,
        t_min=args.imf_t_min,
        t_max=args.imf_t_max,
        time_logit_mean=args.time_logit_mean,
        time_logit_std=args.time_logit_std,
        data_proportion=args.data_proportion,
        cfg_omega=args.cfg_omega,
        cfg_t_min=args.cfg_t_min,
        cfg_t_max=args.cfg_t_max,
        class_dropout_prob=args.class_dropout_prob,
        norm_p=args.norm_p,
        norm_eps=args.norm_eps,
        tangent_warmup_steps=args.tangent_warmup_steps,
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

    # No TTUR by default: AR backbone shares the MeanFlow LR unless overridden.
    if args.ar_lr is None:
        args.ar_lr = args.meanflow_lr

    if not (0.0 <= args.imf_t_min < args.imf_t_max <= 1.0):
        raise ValueError("--imf-t-min/max must satisfy 0 <= min < max <= 1.")
    if not (0.0 <= args.data_proportion <= 1.0):
        raise ValueError("--data-proportion must be in [0, 1].")
    if args.cfg_omega < 1.0:
        raise ValueError("--cfg-omega must be >= 1.")
    if args.cfg_omega > 1.0 and not (0.0 <= args.cfg_t_min < args.cfg_t_max <= 1.0):
        raise ValueError("--cfg-t-min/max must satisfy 0 <= min < max <= 1.")
    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps must be >= 1.")
    if args.meanflow_lr < 0.0:
        raise ValueError("--meanflow-lr must be non-negative.")
    if args.ar_lr < 0.0:
        raise ValueError("--ar-lr must be non-negative.")
    if args.ar_update_ratio < 1:
        raise ValueError("--ar-update-ratio must be >= 1.")
    if args.imf_t_time_factor <= 0.0:
        raise ValueError("--imf-t-time-factor must be positive.")
    if args.imf_h_time_factor <= 0.0:
        raise ValueError("--imf-h-time-factor must be positive.")
    if args.imf_adaln_mod_rms_clip < 0.0:
        raise ValueError("--imf-adaln-mod-rms-clip must be >= 0.")
    if args.tangent_warmup_steps < 0:
        raise ValueError("--tangent-warmup-steps must be >= 0.")
    if args.teacher_ema_backbone:
        # The teacher only enters the loss through the CFG target (v_c - v_u).
        # Without CFG the target is v_g = noise - x0 (exact, model-free), so the
        # flag would be a silent no-op. It is orthogonal to TTUR (which stabilizes
        # the online backbone's update cadence) and composes with any update ratio.
        if args.cfg_omega <= 1.0:
            raise ValueError(
                "--teacher-ema-backbone requires --cfg-omega > 1 (no targets otherwise)."
            )
        if not args.teacher_ema > 0:
            raise ValueError(
                "--teacher-ema-backbone needs a dedicated EMA teacher: "
                "set --teacher-ema > 0."
            )
    if args.global_batch_size % (dist.get_world_size() * args.grad_accum_steps) != 0:
        raise ValueError(
            "--global-batch-size must be divisible by world_size * grad_accum_steps."
        )

    trainer = build_trainer(args, device, logger)
    logger.info(trainer)
    meanflow_named_params = list(meanflow_named_parameters(trainer))
    ar_named_params = list(ar_backbone_named_parameters(trainer.model))
    validate_trainable_partition(
        trainer,
        {
            "meanflow": meanflow_named_params,
            "ar_backbone": ar_named_params,
        },
    )
    meanflow_params = [param for _name, param in meanflow_named_params]
    ar_params = [param for _name, param in ar_named_params]
    trainable_params = sum(p.numel() for p in trainer.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in trainer.parameters())
    logger.info(f"Trainable Parameters: {trainable_params:,}")
    logger.info(f"Total Trainer Parameters: {total_params:,}")
    logger.info(
        "iMF TTUR: "
        f"meanflow_lr={args.meanflow_lr}, ar_lr={args.ar_lr}, "
        f"ar_update_ratio={args.ar_update_ratio}"
    )
    logger.info(
        "iMF stabilization: "
        f"t_time_factor={args.imf_t_time_factor}, "
        f"h_time_factor={args.imf_h_time_factor}, "
        f"adaln_mod_rms_clip={args.imf_adaln_mod_rms_clip}, "
        f"tangent_warmup_steps={args.tangent_warmup_steps}"
    )
    logger.info(f"Trainable MeanFlow head params: {count_parameters(meanflow_params):,}")
    logger.info(f"Trainable AR backbone params: {count_parameters(ar_params):,}")

    optimizer_meanflow = create_optimizer(
        meanflow_named_params,
        args.weight_decay,
        args.meanflow_lr,
        (args.beta1, args.beta2),
        logger,
        "meanflow",
    )
    optimizer_ar = create_optimizer(
        ar_named_params,
        args.weight_decay,
        args.ar_lr,
        (args.beta1, args.beta2),
        logger,
        "ar_backbone",
    )

    ema_trainer = None
    if args.ema > 0:
        ema_trainer = deepcopy(trainer).to(device)
        requires_grad(ema_trainer, False)
        ema_trainer.eval()
        logger.info(
            "Deployment EMA parameters: "
            f"{sum(p.numel() for p in ema_trainer.parameters()):,} "
            f"(decay={args.ema})"
        )

    # Target-teacher EMA: fully decoupled from the deployment EMA above, which is
    # for sampling only. Only meaningful when CFG distillation is on (cfg_omega>1).
    #   teacher_ema <= 0 -> no teacher; targets v_c/v_u use the ONLINE head
    #                       (this is the original iMeanFlow behavior).
    #   teacher_ema  > 0 -> dedicated EMA teacher with its own decay.
    teacher_trainer = None
    if args.cfg_omega > 1.0:
        if args.teacher_ema > 0:
            teacher_trainer = deepcopy(trainer).to(device)
            requires_grad(teacher_trainer, False)
            teacher_trainer.eval()
            logger.info(
                "Teacher EMA parameters: "
                f"{sum(p.numel() for p in teacher_trainer.parameters()):,} "
                f"(dedicated, decay={args.teacher_ema})"
            )
        else:
            logger.info(
                "Teacher EMA: none; targets use the online head (iMF behavior)."
            )

    start_epoch, train_steps = load_resume(
        args,
        trainer,
        ema_trainer,
        optimizer_meanflow,
        optimizer_ar,
        logger,
        teacher_trainer=teacher_trainer,
    )
    if not args.resume:
        if ema_trainer is not None:
            update_ema(ema_trainer, trainer, decay=0.0)
        if teacher_trainer is not None and teacher_trainer is not ema_trainer:
            update_ema(teacher_trainer, trainer, decay=0.0)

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
            optimizer_meanflow.zero_grad(set_to_none=True)
            optimizer_ar.zero_grad(set_to_none=True)
            do_ar_update = train_steps % args.ar_update_ratio == 0
            step_logs = {}
            accum_scale = 1.0 / args.grad_accum_steps
            collect_metrics = (
                args.log_every > 0 and (train_steps + 1) % args.log_every == 0
            )
            tangent_warmup = 1.0
            if args.tangent_warmup_steps > 0:
                tangent_warmup = min(
                    1.0, float(train_steps + 1) / float(args.tangent_warmup_steps)
                )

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
                        ema_head = (
                            teacher_trainer.meanflow_head
                            if teacher_trainer is not None
                            else None
                        )
                        teacher = (
                            teacher_trainer
                            if args.teacher_ema_backbone
                            else None
                        )
                        loss, loss_logs = trainer(
                            images,
                            classes,
                            position_indices=position_indices,
                            ema_head=ema_head,
                            teacher=teacher,
                            log_metrics=collect_metrics,
                            tangent_warmup=tangent_warmup,
                        )
                    (loss * accum_scale).backward()
                    if collect_metrics:
                        micro_logs = {"imf_loss": loss.detach(), **loss_logs}
                        for key, value in micro_logs.items():
                            if torch.is_tensor(value):
                                value = value.detach().float().item()
                            step_logs[key] = step_logs.get(key, 0.0) + float(value)

            meanflow_grad_norm = None
            ar_grad_norm = None
            if args.max_grad_norm > 0:
                meanflow_grad_norm = torch.nn.utils.clip_grad_norm_(
                    meanflow_params, args.max_grad_norm
                )
                if do_ar_update:
                    ar_grad_norm = torch.nn.utils.clip_grad_norm_(
                        ar_params, args.max_grad_norm
                    )
            elif collect_metrics:
                meanflow_grad_norm = compute_grad_norm(meanflow_params, device)
                ar_grad_norm = compute_grad_norm(ar_params, device)
            cur_meanflow_lr = adjust_learning_rate(
                args,
                train_steps,
                optimizer_meanflow,
                args.meanflow_lr,
            )
            cur_ar_lr = adjust_learning_rate(
                args,
                train_steps,
                optimizer_ar,
                args.ar_lr,
            )
            if collect_metrics:
                if meanflow_grad_norm is None:
                    meanflow_grad_norm = compute_grad_norm(meanflow_params, device)
                if ar_grad_norm is None:
                    ar_grad_norm = compute_grad_norm(ar_params, device)
                grad_norm = (meanflow_grad_norm.pow(2) + ar_grad_norm.pow(2)).sqrt()
                logs = {
                    key: value / args.grad_accum_steps
                    for key, value in step_logs.items()
                }
                logs.update(selected_meanflow_param_stats(get_orig_model(trainer)))
                logs["lr_meanflow"] = cur_meanflow_lr
                logs["lr_ar"] = cur_ar_lr
                logs["lr_ar_effective"] = cur_ar_lr if do_ar_update else 0.0
                logs["ar_update"] = float(do_ar_update)
                logs["grad_norm"] = grad_norm.detach().float().item()
                logs["grad_meanflow_norm"] = meanflow_grad_norm.detach().float().item()
                logs["grad_ar_backbone_norm"] = ar_grad_norm.detach().float().item()
            optimizer_meanflow.step()
            if do_ar_update:
                optimizer_ar.step()

            if ema_trainer is not None:
                update_ema(ema_trainer, get_orig_model(trainer), decay=args.ema)
                ema_trainer.model.vae.eval()
            if teacher_trainer is not None and teacher_trainer is not ema_trainer:
                update_ema(
                    teacher_trainer, get_orig_model(trainer), decay=args.teacher_ema
                )
                teacher_trainer.model.vae.eval()

            if collect_metrics:
                update_running(running, running_counts, logs)
            log_count += 1
            train_steps += 1
            epoch_steps += 1

            if collect_metrics:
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
                    optimizer_meanflow,
                    optimizer_ar,
                    logger,
                    teacher_trainer=teacher_trainer,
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
                optimizer_meanflow,
                optimizer_ar,
                logger,
                teacher_trainer=teacher_trainer,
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
    parser.add_argument("--meanflow-lr", type=float, default=1e-4)
    parser.add_argument(
        "--ar-lr",
        type=float,
        default=None,
        help="AR backbone LR. Defaults to --meanflow-lr (single LR, no TTUR). "
        "Set lower to enable TTUR (an extension beyond iMeanFlow).",
    )
    parser.add_argument(
        "--ar-update-ratio",
        type=int,
        default=1,
        help="Update the AR backbone once every N optimizer steps. 1 = every "
        "step (iMeanFlow). >1 enables TTUR (an extension beyond iMeanFlow).",
    )
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--max-grad-norm", type=float, default=0.0)
    parser.add_argument(
        "--ema",
        type=float,
        default=0.9999,
        help="Deployment EMA decay: averaged full model used for sampling, "
        "preview and the exported checkpoint ONLY. Does not affect training "
        "targets. Set <=0 to disable.",
    )
    parser.add_argument(
        "--teacher-ema",
        type=float,
        default=-1.0,
        help="Target-teacher EMA decay (fully decoupled from --ema). The only "
        "switch affecting the CFG targets v_c/v_u when --cfg-omega > 1. "
        "<=0 (default): no teacher, targets use the ONLINE head (iMeanFlow "
        "behavior). >0: maintain a dedicated EMA teacher with this decay.",
    )
    parser.add_argument(
        "--teacher-ema-backbone",
        action="store_true",
        help="Option 2: also draw the target-side conditioning vector from the "
        "teacher EMA backbone (not just the head). Only affects the CFG target, so "
        "it requires --cfg-omega > 1. Orthogonal to TTUR; costs one extra backbone "
        "forward per step.",
    )
    parser.add_argument("--token-sample-size", type=int, default=-1)
    parser.add_argument("--time-logit-mean", type=float, default=-0.4)
    parser.add_argument("--time-logit-std", type=float, default=1.0)
    parser.add_argument("--imf-t-min", type=float, default=0.0)
    parser.add_argument("--imf-t-max", type=float, default=1.0)
    parser.add_argument("--imf-t-time-factor", type=float, default=8.0)
    parser.add_argument("--imf-h-time-factor", type=float, default=8.0)
    parser.add_argument(
        "--imf-adaln-mod-rms-clip",
        type=float,
        default=1.0,
        help="RMS cap for AdaLN scale/shift/gate modulation. 0 disables.",
    )
    parser.add_argument(
        "--tangent-warmup-steps",
        type=int,
        default=10000,
        help="Linearly warm up the JVP time direction over this many optimizer steps.",
    )
    parser.add_argument("--data-proportion", type=float, default=0.5)
    parser.add_argument("--cfg-omega", type=float, default=8.0)
    parser.add_argument("--cfg-t-min", type=float, default=0.4)
    parser.add_argument("--cfg-t-max", type=float, default=0.65)
    parser.add_argument("--class-dropout-prob", type=float, default=0.1)
    parser.add_argument("--norm-p", type=float, default=1.0)
    parser.add_argument("--norm-eps", type=float, default=0.01)
    parser.add_argument("--num-sampling-steps", type=int, default=1)
    parser.add_argument("--preview-steps", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--keep-freq", type=int, default=20)
    parser.add_argument("--preview-every", type=int, default=-1)
    parser.add_argument("--preview-num", type=int, default=16)
    parser.add_argument("--preview-batch-size", type=int, default=8)
    parser.add_argument("--preview-dir", type=str, default="")
    parser.add_argument("--preview-seed", type=int, default=1234)
    parser.add_argument("--preview-cfg", type=float, default=1.0)
    parser.add_argument(
        "--mixed-precision", type=str, default="bf16", choices=["none", "bf16"]
    )
    main(parser.parse_args())
