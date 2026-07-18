import copy
import hashlib
import os
import sys
import time
from contextlib import nullcontext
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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from SphereAR.dataset import build_dataset
from SphereAR.model import create_model, get_model_args
from SphereAR.utils import create_logger, requires_grad, update_ema
from distill_baked_cfg.distiller import (
    BAKED_CFG_MODE,
    ORACLE_DISTILL_MODE,
    ORACLE_NORMALIZATION_ORDER,
    unwrap_model,
)
from distill_baked_cfg.heads import BakedCFGHead, EXPERIMENT_B
from distill_baked_cfg.null_probe import NULL_PROBE_MODE, NullResidualProbe
from distill_baked_cfg.null_probe_distiller import NullProbeDistiller
from distill_dmd2.heads import OneStepHead


ARCHITECTURE_FIELDS = (
    "model",
    "image_size",
    "patch_size",
    "num_classes",
    "cls_token_num",
    "latent_dim",
    "diff_batch_mul",
    "grad_checkpointing",
)


def init_distributed_mode():
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    dist.barrier()
    return dist.get_rank(), dist.get_world_size(), local_rank, device


def file_sha256(path, chunk_size=8 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_baked_checkpoint(args):
    checkpoint = torch.load(args.baked_ckpt, map_location="cpu", weights_only=False)
    if checkpoint.get("baked_cfg_mode") != BAKED_CFG_MODE:
        raise ValueError("Stage 1 requires a paired baked-CFG checkpoint.")
    if checkpoint.get("experiment") != EXPERIMENT_B:
        raise ValueError("Stage 1 requires a successful Experiment-B checkpoint.")
    saved_args = checkpoint.get("args")
    if saved_args is None:
        raise KeyError("Experiment-B checkpoint is missing args metadata.")
    for field in ARCHITECTURE_FIELDS:
        if hasattr(saved_args, field):
            setattr(args, field, getattr(saved_args, field))
    if not args.teacher_ckpt:
        args.teacher_ckpt = getattr(saved_args, "teacher_ckpt", "")
    if not args.teacher_ckpt:
        raise ValueError("Teacher checkpoint is absent from CLI and B metadata.")
    metadata = checkpoint.get("oracle", {})
    required = (
        "path",
        "sha256",
        "distill_mode",
        "normalization_order",
        "shared_noise",
        "cfg_scale",
        "cfg_schedule",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise KeyError(f"Experiment-B oracle metadata is missing {missing}.")
    if metadata["distill_mode"] != ORACLE_DISTILL_MODE:
        raise ValueError("Experiment-B uses an incompatible endpoint oracle.")
    if metadata["normalization_order"] != ORACLE_NORMALIZATION_ORDER:
        raise ValueError("Experiment-B uses an incompatible normalization order.")
    if metadata["shared_noise"] is not True:
        raise ValueError("Experiment-B does not guarantee shared oracle noise.")
    return checkpoint, metadata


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
    return teacher


def build_frozen_heads(teacher, baked_checkpoint, metadata, device, no_baked_ema):
    baked_head = BakedCFGHead(teacher.head, EXPERIMENT_B).to(device)
    baked_key = "student_head" if no_baked_ema else "ema_student_head"
    if baked_key not in baked_checkpoint:
        raise KeyError(f"Experiment-B checkpoint is missing {baked_key}.")
    baked_head.load_state_dict(baked_checkpoint[baked_key], strict=True)
    baked_head.eval()
    requires_grad(baked_head, False)

    oracle_checkpoint = torch.load(
        metadata["path"], map_location="cpu", weights_only=False
    )
    if oracle_checkpoint.get("distill_mode") != ORACLE_DISTILL_MODE:
        raise ValueError("Endpoint oracle checkpoint has an incompatible mode.")
    oracle_head = OneStepHead(teacher.head).to(device)
    oracle_head.load_state_dict(oracle_checkpoint["student_head"], strict=True)
    oracle_head.eval()
    requires_grad(oracle_head, False)
    return baked_head, baked_key, oracle_head


def create_loader(args, path, rank, world_size, training):
    dataset_args = copy.copy(args)
    dataset_args.data_path = path
    dataset = build_dataset(dataset_args)
    dataset.set_epoch(0)
    dataset.set_aug_ratio(1.0 if training else 0.0)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=training,
        seed=args.global_seed,
    )
    global_batch = (
        args.global_batch_size
        if training
        else args.validation_batch_size * world_size
    )
    accum = args.grad_accum_steps if training else 1
    per_gpu_batch = global_batch // (world_size * accum)
    if per_gpu_batch <= 0:
        raise ValueError("The configured global batch produces an empty microbatch.")
    loader = DataLoader(
        dataset,
        batch_size=per_gpu_batch,
        sampler=sampler,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=training,
    )
    return dataset, sampler, loader


def sample_positions(seq_len, sample_size, device):
    if sample_size <= 0 or sample_size >= seq_len:
        return torch.arange(seq_len, device=device)
    return torch.randperm(seq_len, device=device)[:sample_size].sort().values


def grad_norm(parameters, device):
    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not grads:
        return torch.zeros((), device=device)
    return torch.stack([grad.detach().float().norm() for grad in grads]).norm()


def reduce_mean(value):
    value = value.detach().float().clone()
    dist.all_reduce(value)
    return value / dist.get_world_size()


def checkpoint_metadata(args, baked_checkpoint, baked_sha, oracle_metadata):
    return {
        "baked_checkpoint": os.path.abspath(args.baked_ckpt),
        "baked_sha256": baked_sha,
        "baked_epoch": baked_checkpoint.get("epoch"),
        "baked_step": baked_checkpoint.get("step"),
        "baked_weight_source": "student_head" if args.no_baked_ema else "ema_student_head",
        "oracle_checkpoint": os.path.abspath(oracle_metadata["path"]),
        "oracle_sha256": oracle_metadata["sha256"],
        "normalization_order": oracle_metadata["normalization_order"],
        "shared_noise": oracle_metadata["shared_noise"],
        "cfg_scale": oracle_metadata["cfg_scale"],
        "cfg_schedule": oracle_metadata["cfg_schedule"],
        "probe_hidden_dim": args.probe_hidden_dim,
        "probe_depth": args.probe_depth,
        "probe_expansion": args.probe_expansion,
    }


def save_checkpoint(
    args,
    epoch,
    step,
    probe,
    ema_probe,
    optimizer,
    metadata,
    logger,
    keep_epoch=False,
):
    checkpoint = {
        "single_ar_mode": NULL_PROBE_MODE,
        "null_probe": unwrap_model(probe).state_dict(),
        "ema_null_probe": ema_probe.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "upstream": metadata,
        "args": args,
    }
    os.makedirs(args.results_dir, exist_ok=True)
    torch.save(checkpoint, os.path.join(args.results_dir, "last.pt"))
    if keep_epoch and args.keep_freq > 0 and epoch % args.keep_freq == 0:
        torch.save(checkpoint, os.path.join(args.results_dir, f"epoch_{epoch}.pt"))
    logger.info(f"Saved null-probe checkpoint at step {step}.")


def load_resume(args, probe, ema_probe, optimizer, expected_metadata):
    if not args.resume:
        return 0, 0
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
    if checkpoint.get("single_ar_mode") != NULL_PROBE_MODE:
        raise ValueError("Resume checkpoint is not a Stage-1 null probe.")
    saved = checkpoint.get("upstream", {})
    for key in (
        "baked_sha256",
        "baked_weight_source",
        "oracle_sha256",
        "cfg_scale",
        "cfg_schedule",
        "probe_hidden_dim",
        "probe_depth",
        "probe_expansion",
    ):
        if saved.get(key) != expected_metadata.get(key):
            raise ValueError(f"Resume metadata mismatch for {key}.")
    unwrap_model(probe).load_state_dict(checkpoint["null_probe"], strict=True)
    ema_probe.load_state_dict(checkpoint["ema_null_probe"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["epoch"], checkpoint["step"]


@torch.no_grad()
def validate(args, distiller, loader, device, ptdtype):
    probe = unwrap_model(distiller.null_probe)
    was_training = probe.training
    probe.eval()
    sums = {}
    position_sums = {}
    count = torch.zeros((), device=device, dtype=torch.float64)
    for batch_index, (images, classes) in enumerate(loader):
        if batch_index >= args.validation_batches:
            break
        images = images.to(device, non_blocking=True).contiguous(
            memory_format=torch.channels_last
        )
        classes = classes.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=ptdtype):
            latents = distiller.encode_real_latents(images)
            prediction, target, diagnostics = distiller.paired_real_prefix(
                classes, latents
            )
            _, logs = distiller.loss(
                prediction,
                target,
                diagnostics,
                args.token_loss_weight,
                args.fused_loss_weight,
                args.uncond_loss_weight,
            )
        batch = images.shape[0]
        count.add_(batch)
        for key, value in logs.items():
            if key.endswith("_by_position"):
                position_sums[key] = position_sums.get(
                    key, torch.zeros_like(value, dtype=torch.float64)
                ) + value.double() * batch
            else:
                sums[key] = sums.get(
                    key, torch.zeros((), device=device, dtype=torch.float64)
                ) + value.double() * batch
    dist.all_reduce(count)
    for value in sums.values():
        dist.all_reduce(value)
    for value in position_sums.values():
        dist.all_reduce(value)
    if was_training:
        probe.train()
    metrics = {key: value / count for key, value in sums.items()}
    metrics.update({key: value / count for key, value in position_sums.items()})
    return metrics


def main(args):
    assert torch.cuda.is_available(), "Stage-1 training requires CUDA."
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    baked_checkpoint, oracle_metadata = load_baked_checkpoint(args)
    rank, world_size, local_rank, device = init_distributed_mode()
    args.rank = rank
    args.world_size = world_size
    args.gpu = local_rank
    torch.manual_seed(args.global_seed * world_size + rank)
    os.makedirs(args.results_dir, exist_ok=True)
    logger = create_logger(args.results_dir if rank == 0 else None)
    logger.info(args)

    hashes = [None, None]
    if rank == 0:
        hashes[0] = file_sha256(args.baked_ckpt)
        hashes[1] = file_sha256(oracle_metadata["path"])
    dist.broadcast_object_list(hashes, src=0)
    if hashes[1] != oracle_metadata["sha256"]:
        raise ValueError("Endpoint oracle SHA256 does not match B metadata.")
    metadata = checkpoint_metadata(args, baked_checkpoint, hashes[0], oracle_metadata)
    logger.info(f"Stage-1 upstream metadata: {metadata}")

    teacher = load_teacher(args, device, logger)
    baked_head, _, oracle_head = build_frozen_heads(
        teacher, baked_checkpoint, oracle_metadata, device, args.no_baked_ema
    )
    del baked_checkpoint
    probe = NullResidualProbe(
        baked_head.condition_dim,
        teacher.h * teacher.w,
        args.probe_hidden_dim,
        args.probe_depth,
        args.probe_expansion,
    ).to(device)
    ema_probe = copy.deepcopy(probe).eval()
    requires_grad(ema_probe, False)
    probe = DDP(probe, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(
        probe.parameters(),
        lr=args.probe_lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    start_epoch, train_steps = load_resume(
        args, probe, ema_probe, optimizer, metadata
    )
    distiller = NullProbeDistiller(
        teacher,
        probe,
        baked_head,
        oracle_head,
        oracle_metadata["cfg_scale"],
        oracle_metadata["cfg_schedule"],
        args.head_token_batch_size,
        args.feature_cosine_weight,
    )
    ptdtype = {"none": torch.float32, "bf16": torch.bfloat16}[
        args.mixed_precision
    ]
    dataset, sampler, loader = create_loader(
        args, args.data_path, rank, world_size, training=True
    )
    validation_dataset = validation_sampler = validation_loader = None
    if args.validation_data_path:
        validation_dataset, validation_sampler, validation_loader = create_loader(
            args, args.validation_data_path, rank, world_size, training=False
        )
    writer = (
        SummaryWriter(args.tensorboard_dir or os.path.join(args.results_dir, "tensorboard"))
        if rank == 0 and args.tensorboard
        else None
    )
    steps_per_epoch = len(dataset) // args.global_batch_size
    max_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    logger.info(
        f"Training Stage-1 probe with {sum(p.numel() for p in probe.parameters()):,} "
        f"parameters for up to {max_steps} steps."
    )
    timer = time.time()
    running = {}
    running_count = 0

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        if validation_dataset is not None:
            validation_dataset.set_epoch(epoch)
            validation_sampler.set_epoch(epoch)
        iterator = iter(loader)
        completed_epoch_steps = min(
            max(0, train_steps - epoch * steps_per_epoch), steps_per_epoch
        )
        for _ in range(completed_epoch_steps * args.grad_accum_steps):
            try:
                next(iterator)
            except StopIteration:
                break
        epoch_steps = completed_epoch_steps
        while epoch_steps < steps_per_epoch and train_steps < max_steps:
            optimizer.zero_grad(set_to_none=True)
            step_logs = {}
            completed = 0
            for accum_index in range(args.grad_accum_steps):
                try:
                    images, classes = next(iterator)
                except StopIteration:
                    break
                completed += 1
                images = images.to(device, non_blocking=True).contiguous(
                    memory_format=torch.channels_last
                )
                classes = classes.to(device, non_blocking=True)
                positions = sample_positions(
                    distiller.seq_len, args.token_sample_size, device
                )
                sync = accum_index == args.grad_accum_steps - 1
                context = nullcontext() if sync else probe.no_sync()
                with context:
                    with torch.amp.autocast("cuda", dtype=ptdtype):
                        latents = distiller.encode_real_latents(images)
                        prediction, target, diagnostics = distiller.paired_real_prefix(
                            classes, latents, positions
                        )
                        loss, logs = distiller.loss(
                            prediction,
                            target,
                            diagnostics,
                            args.token_loss_weight,
                            args.fused_loss_weight,
                            args.uncond_loss_weight,
                        )
                    (loss / args.grad_accum_steps).backward()
                for key, value in logs.items():
                    if key.endswith("_by_position"):
                        continue
                    step_logs[key] = step_logs.get(key, 0.0) + float(value)
            if completed != args.grad_accum_steps:
                break
            probe_grad = grad_norm(probe.parameters(), device)
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(probe.parameters(), args.max_grad_norm)
            optimizer.step()
            update_ema(ema_probe, unwrap_model(probe), args.ema_decay)
            train_steps += 1
            epoch_steps += 1
            for key, value in step_logs.items():
                running[key] = running.get(key, 0.0) + value / args.grad_accum_steps
            running["grad_norm"] = running.get("grad_norm", 0.0) + float(probe_grad)
            running_count += 1

            if train_steps % args.log_every == 0:
                elapsed = time.time() - timer
                reduced = {
                    key: float(
                        reduce_mean(torch.tensor(value / running_count, device=device))
                    )
                    for key, value in running.items()
                }
                logger.info(
                    f"(step={train_steps:07d}) "
                    + ", ".join(f"{k}: {v:.6f}" for k, v in sorted(reduced.items()))
                    + f", steps/s: {running_count / max(elapsed, 1e-6):.3f}"
                )
                if writer is not None:
                    for key, value in reduced.items():
                        writer.add_scalar(f"train/{key}", value, train_steps)
                running = {}
                running_count = 0
                timer = time.time()

            if (
                validation_loader is not None
                and args.validate_every > 0
                and train_steps % args.validate_every == 0
            ):
                online_probe = distiller.null_probe
                distiller.null_probe = ema_probe
                metrics = validate(args, distiller, validation_loader, device, ptdtype)
                distiller.null_probe = online_probe
                logger.info(
                    f"Validation step {train_steps}: "
                    f"token_cosine={float(metrics['token_cosine']):.6f}, "
                    f"fused_cosine={float(metrics['fused_cosine']):.6f}, "
                    f"uncond_cosine={float(metrics['uncond_cosine']):.6f}"
                )
                if writer is not None:
                    for key, value in metrics.items():
                        if value.ndim == 0:
                            writer.add_scalar(f"validation/{key}", value, train_steps)

            if rank == 0 and args.ckpt_every > 0 and train_steps % args.ckpt_every == 0:
                save_checkpoint(
                    args, epoch, train_steps, probe, ema_probe, optimizer, metadata, logger
                )

        epoch_complete = epoch_steps >= steps_per_epoch
        save_epoch = epoch + 1 if epoch_complete else epoch
        if rank == 0:
            save_checkpoint(
                args,
                save_epoch,
                train_steps,
                probe,
                ema_probe,
                optimizer,
                metadata,
                logger,
                keep_epoch=epoch_complete,
            )
        dist.barrier()
        if train_steps >= max_steps:
            break

    if writer is not None:
        writer.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = get_model_args()
    parser.add_argument("--baked-ckpt", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--teacher-no-ema", action="store_true")
    parser.add_argument("--no-baked-ema", action="store_true")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--validation-data-path", type=str, default="")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--probe-hidden-dim", type=int, default=512)
    parser.add_argument("--probe-depth", type=int, default=2)
    parser.add_argument("--probe-expansion", type=float, default=2.0)
    parser.add_argument("--probe-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--token-loss-weight", type=float, default=1.0)
    parser.add_argument("--fused-loss-weight", type=float, default=1.0)
    parser.add_argument("--uncond-loss-weight", type=float, default=0.25)
    parser.add_argument("--feature-cosine-weight", type=float, default=1.0)
    parser.add_argument("--token-sample-size", type=int, default=64)
    parser.add_argument("--head-token-batch-size", type=int, default=4096)
    parser.add_argument("--mixed-precision", choices=["none", "bf16"], default="bf16")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--keep-freq", type=int, default=5)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--validation-batch-size", type=int, default=4)
    parser.add_argument("--tensorboard", action="store_true", default=True)
    parser.add_argument("--tensorboard-dir", type=str, default="")
    parser.add_argument("--compile-model", action="store_true")
    args = parser.parse_args()
    world_size = int(os.environ["WORLD_SIZE"])
    if args.global_batch_size % (world_size * args.grad_accum_steps) != 0:
        raise ValueError(
            "global_batch_size must be divisible by world_size * grad_accum_steps."
        )
    main(args)
