import copy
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
from torch.utils.tensorboard import SummaryWriter

from SphereAR.model import create_model, get_model_args
from SphereAR.utils import create_logger, requires_grad, update_ema
from distill_baked_cfg.distiller import unwrap_model
from distill_baked_cfg.single_ar_stage2 import (
    SINGLE_AR_STAGE2_MODE,
    SingleARStage2Student,
)
from distill_baked_cfg.stage2_distiller import SingleARStage2Distiller
from distill_baked_cfg.train_null_probe import (
    build_frozen_heads,
    create_loader,
    file_sha256,
    grad_norm,
    init_distributed_mode,
    load_baked_checkpoint,
    reduce_mean,
    sample_positions,
)


def load_stage2_teacher(args, device, logger):
    teacher = create_model(args, device)
    checkpoint = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    if "ema" in checkpoint and not args.teacher_no_ema:
        source = "ema"
        logger.info("Loaded teacher EMA weights.")
    elif "model" in checkpoint:
        source = "model"
        logger.info("Loaded teacher model weights.")
    else:
        raise ValueError(f"Cannot find requested teacher weights in {args.teacher_ckpt}")
    teacher.load_state_dict(checkpoint[source], strict=True)
    teacher.eval()
    requires_grad(teacher, False)
    return teacher, source


def stage2_metadata(
    args, baked_checkpoint, hashes, oracle_metadata, teacher_weight_source
):
    return {
        "teacher_checkpoint": os.path.abspath(args.teacher_ckpt),
        "teacher_sha256": hashes[0],
        "teacher_weight_source": teacher_weight_source,
        "baked_checkpoint": os.path.abspath(args.baked_ckpt),
        "baked_sha256": hashes[1],
        "baked_epoch": baked_checkpoint.get("epoch"),
        "baked_step": baked_checkpoint.get("step"),
        "baked_weight_source": (
            "student_head" if args.no_baked_ema else "ema_student_head"
        ),
        "oracle_checkpoint": os.path.abspath(oracle_metadata["path"]),
        "oracle_sha256": oracle_metadata["sha256"],
        "normalization_order": oracle_metadata["normalization_order"],
        "shared_noise": oracle_metadata["shared_noise"],
        "cfg_scale": oracle_metadata["cfg_scale"],
        "cfg_schedule": oracle_metadata["cfg_schedule"],
        "adapter_dim": args.adapter_dim,
        "prompt_hidden_dim": args.prompt_hidden_dim,
        "readout_hidden_dim": args.readout_hidden_dim,
        "readout_depth": args.readout_depth,
        "readout_expansion": args.readout_expansion,
        "ar_capacity": "post_block_bottleneck_adapters",
    }


def save_checkpoint(
    args,
    epoch,
    step,
    student,
    ema_student,
    optimizer,
    metadata,
    logger,
    keep_epoch=False,
):
    checkpoint = {
        "single_ar_mode": SINGLE_AR_STAGE2_MODE,
        "student": unwrap_model(student).state_dict(),
        "ema_student": ema_student.state_dict(),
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
    logger.info(f"Saved Stage-2 checkpoint at step {step}.")


def load_resume(args, student, ema_student, optimizer, expected_metadata):
    if not args.resume:
        return 0, 0
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
    if checkpoint.get("single_ar_mode") != SINGLE_AR_STAGE2_MODE:
        raise ValueError("Resume checkpoint is not a Stage-2 single-AR model.")
    saved = checkpoint.get("upstream", {})
    for key in (
        "teacher_sha256",
        "teacher_weight_source",
        "baked_sha256",
        "baked_weight_source",
        "oracle_sha256",
        "cfg_scale",
        "cfg_schedule",
        "adapter_dim",
        "prompt_hidden_dim",
        "readout_hidden_dim",
        "readout_depth",
        "readout_expansion",
    ):
        if saved.get(key) != expected_metadata.get(key):
            raise ValueError(f"Resume metadata mismatch for {key}.")
    unwrap_model(student).load_state_dict(checkpoint["student"], strict=True)
    ema_student.load_state_dict(checkpoint["ema_student"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["epoch"], checkpoint["step"]


@torch.no_grad()
def validate(args, distiller, loader, device, ptdtype):
    student = unwrap_model(distiller.student)
    was_training = student.training
    student.eval()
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
                args.cond_loss_weight,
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
        student.train()
    metrics = {key: value / count for key, value in sums.items()}
    metrics.update({key: value / count for key, value in position_sums.items()})
    return metrics


def main(args):
    assert torch.cuda.is_available(), "Stage-2 training requires CUDA."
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

    hashes = [None, None, None]
    if rank == 0:
        hashes[0] = file_sha256(args.teacher_ckpt)
        hashes[1] = file_sha256(args.baked_ckpt)
        hashes[2] = file_sha256(oracle_metadata["path"])
    dist.broadcast_object_list(hashes, src=0)
    if hashes[2] != oracle_metadata["sha256"]:
        raise ValueError("Endpoint oracle SHA256 does not match B metadata.")
    teacher, teacher_weight_source = load_stage2_teacher(args, device, logger)
    metadata = stage2_metadata(
        args,
        baked_checkpoint,
        hashes,
        oracle_metadata,
        teacher_weight_source,
    )
    logger.info(f"Stage-2 upstream metadata: {metadata}")

    baked_head, _, oracle_head = build_frozen_heads(
        teacher, baked_checkpoint, oracle_metadata, device, args.no_baked_ema
    )
    del baked_checkpoint
    student = SingleARStage2Student(
        baked_head.condition_dim,
        len(teacher.layers),
        teacher.h * teacher.w,
        args.adapter_dim,
        args.prompt_hidden_dim,
        args.readout_hidden_dim,
        args.readout_depth,
        args.readout_expansion,
    ).to(device)
    ema_student = copy.deepcopy(student).eval()
    requires_grad(ema_student, False)
    student = DDP(student, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.student_lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    start_epoch, train_steps = load_resume(
        args, student, ema_student, optimizer, metadata
    )
    distiller = SingleARStage2Distiller(
        teacher,
        student,
        baked_head,
        oracle_head,
        oracle_metadata["cfg_scale"],
        oracle_metadata["cfg_schedule"],
        args.head_token_batch_size,
        args.feature_cosine_weight,
        not args.no_ar_checkpointing,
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
    trainable = sum(parameter.numel() for parameter in student.parameters())
    backbone = sum(parameter.numel() for parameter in teacher.layers.parameters())
    logger.info(
        f"Training Stage-2 with {trainable:,} trainable parameters "
        f"({100.0 * trainable / backbone:.2f}% of AR block parameters) for "
        f"up to {max_steps} steps."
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
                context = nullcontext() if sync else student.no_sync()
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
                            args.cond_loss_weight,
                            args.uncond_loss_weight,
                        )
                    (loss / args.grad_accum_steps).backward()
                for key, value in logs.items():
                    if not key.endswith("_by_position"):
                        step_logs[key] = step_logs.get(key, 0.0) + float(value)
            if completed != args.grad_accum_steps:
                break
            student_grad = grad_norm(student.parameters(), device)
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
            optimizer.step()
            update_ema(ema_student, unwrap_model(student), args.ema_decay)
            train_steps += 1
            epoch_steps += 1
            for key, value in step_logs.items():
                running[key] = running.get(key, 0.0) + value / args.grad_accum_steps
            running["grad_norm"] = running.get("grad_norm", 0.0) + float(student_grad)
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
                    + ", ".join(f"{key}: {value:.6f}" for key, value in sorted(reduced.items()))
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
                online_student = distiller.student
                distiller.student = ema_student
                metrics = validate(args, distiller, validation_loader, device, ptdtype)
                distiller.student = online_student
                logger.info(
                    f"Validation step {train_steps}: "
                    f"token={float(metrics['token_cosine']):.6f}, "
                    f"fused={float(metrics['fused_cosine']):.6f}, "
                    f"cond={float(metrics['cond_cosine']):.6f}, "
                    f"uncond={float(metrics['uncond_cosine']):.6f}"
                )
                if writer is not None:
                    for key, value in metrics.items():
                        if value.ndim == 0:
                            writer.add_scalar(f"validation/{key}", value, train_steps)

            if rank == 0 and args.ckpt_every > 0 and train_steps % args.ckpt_every == 0:
                save_checkpoint(
                    args,
                    epoch,
                    train_steps,
                    student,
                    ema_student,
                    optimizer,
                    metadata,
                    logger,
                )

        epoch_complete = epoch_steps >= steps_per_epoch
        save_epoch = epoch + 1 if epoch_complete else epoch
        if rank == 0:
            save_checkpoint(
                args,
                save_epoch,
                train_steps,
                student,
                ema_student,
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
    parser.add_argument("--global-batch-size", type=int, default=128)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--adapter-dim", type=int, default=64)
    parser.add_argument("--prompt-hidden-dim", type=int, default=512)
    parser.add_argument("--readout-hidden-dim", type=int, default=512)
    parser.add_argument("--readout-depth", type=int, default=2)
    parser.add_argument("--readout-expansion", type=float, default=2.0)
    parser.add_argument("--student-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--token-loss-weight", type=float, default=1.0)
    parser.add_argument("--fused-loss-weight", type=float, default=1.0)
    parser.add_argument("--cond-loss-weight", type=float, default=0.1)
    parser.add_argument("--uncond-loss-weight", type=float, default=0.1)
    parser.add_argument("--feature-cosine-weight", type=float, default=1.0)
    parser.add_argument("--token-sample-size", type=int, default=64)
    parser.add_argument("--head-token-batch-size", type=int, default=4096)
    parser.add_argument("--no-ar-checkpointing", action="store_true")
    parser.add_argument("--mixed-precision", choices=["none", "bf16"], default="bf16")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--keep-freq", type=int, default=5)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--validation-batch-size", type=int, default=2)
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
