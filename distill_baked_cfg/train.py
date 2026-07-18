import copy
import hashlib
import os
import sys
import time
from contextlib import ExitStack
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
    BakedCFGDistiller,
    unwrap_model,
)
from distill_baked_cfg.heads import BakedCFGHead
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
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    dist.barrier()
    return rank, world_size, local_rank, device


def file_sha256(path, chunk_size=8 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_oracle_checkpoint(args):
    if not os.path.isfile(args.oracle_ckpt):
        raise FileNotFoundError(f"Oracle checkpoint not found: {args.oracle_ckpt}")
    checkpoint = torch.load(args.oracle_ckpt, map_location="cpu", weights_only=False)
    if checkpoint.get("distill_mode") != ORACLE_DISTILL_MODE:
        raise ValueError(
            f"{args.oracle_ckpt} uses distill_mode="
            f"{checkpoint.get('distill_mode')!r}; expected "
            f"{ORACLE_DISTILL_MODE!r}."
        )
    if "student_head" not in checkpoint or "args" not in checkpoint:
        raise KeyError("Oracle checkpoint must contain student_head and args.")
    oracle_args = checkpoint["args"]
    for field in ARCHITECTURE_FIELDS:
        if hasattr(oracle_args, field):
            setattr(args, field, getattr(oracle_args, field))
    if not args.teacher_ckpt:
        args.teacher_ckpt = getattr(oracle_args, "teacher_ckpt", "")
    if not args.teacher_ckpt:
        raise ValueError(
            "--teacher-ckpt was not provided and is absent from the oracle metadata."
        )
    return checkpoint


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


def build_heads(teacher, oracle_checkpoint, experiment, device):
    oracle_head = OneStepHead(teacher.head).to(device)
    oracle_head.load_state_dict(oracle_checkpoint["student_head"], strict=True)
    oracle_head.eval()
    requires_grad(oracle_head, False)

    student_head = BakedCFGHead(teacher.head, experiment).to(device)
    student_head.initialize_base_from_oracle(oracle_head)
    return oracle_head, student_head


def create_loader(args, data_path, rank, world_size, training):
    dataset_args = copy.copy(args)
    dataset_args.data_path = data_path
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
    global_batch_size = (
        args.global_batch_size
        if training or args.validation_batch_size <= 0
        else args.validation_batch_size * world_size
    )
    grad_accum_steps = args.grad_accum_steps if training else 1
    per_gpu_batch = global_batch_size // (world_size * grad_accum_steps)
    if per_gpu_batch <= 0:
        raise ValueError(
            "global_batch_size must be at least world_size * grad_accum_steps."
        )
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


def ddp_sync_context(module, sync_gradients):
    stack = ExitStack()
    if not sync_gradients:
        stack.enter_context(module.no_sync())
    return stack


def grad_norm(parameters, device):
    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not grads:
        return torch.zeros((), device=device)
    return torch.stack([grad.detach().float().norm() for grad in grads]).norm()


def reduce_mean(value):
    value = value.detach().float().clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value / dist.get_world_size()


def oracle_metadata(args, oracle_checkpoint, oracle_sha256):
    return {
        "path": os.path.abspath(args.oracle_ckpt),
        "sha256": oracle_sha256,
        "distill_mode": oracle_checkpoint["distill_mode"],
        "epoch": oracle_checkpoint.get("epoch"),
        "step": oracle_checkpoint.get("step"),
        "normalization_order": ORACLE_NORMALIZATION_ORDER,
        "shared_noise": True,
        "cfg_scale": args.cfg_scale,
        "cfg_schedule": args.cfg_schedule,
    }


def save_checkpoint(
    args,
    epoch,
    step,
    student_head,
    ema_student_head,
    optimizer,
    metadata,
    logger,
    keep_epoch=False,
):
    checkpoint = {
        "baked_cfg_mode": BAKED_CFG_MODE,
        "experiment": args.experiment,
        "student_head": unwrap_model(student_head).state_dict(),
        "ema_student_head": ema_student_head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "oracle": metadata,
        "args": args,
    }
    os.makedirs(args.results_dir, exist_ok=True)
    torch.save(checkpoint, os.path.join(args.results_dir, "last.pt"))
    if keep_epoch and args.keep_freq > 0 and epoch % args.keep_freq == 0:
        torch.save(
            checkpoint, os.path.join(args.results_dir, f"epoch_{epoch}.pt")
        )
    logger.info(f"Saved baked-CFG checkpoint at step {step}.")


def load_resume(
    args,
    student_head,
    ema_student_head,
    optimizer,
    expected_metadata,
):
    if not args.resume:
        return 0, 0
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
    if checkpoint.get("baked_cfg_mode") != BAKED_CFG_MODE:
        raise ValueError("Resume checkpoint is not a paired baked-CFG checkpoint.")
    if checkpoint.get("experiment") != args.experiment:
        raise ValueError(
            f"Resume experiment {checkpoint.get('experiment')!r} does not match "
            f"{args.experiment!r}."
        )
    saved_oracle = checkpoint.get("oracle", {})
    for key in ("sha256", "normalization_order", "cfg_scale", "cfg_schedule"):
        if saved_oracle.get(key) != expected_metadata.get(key):
            raise ValueError(
                f"Resume oracle metadata mismatch for {key}: "
                f"{saved_oracle.get(key)!r} != {expected_metadata.get(key)!r}."
            )
    unwrap_model(student_head).load_state_dict(checkpoint["student_head"], strict=True)
    ema_student_head.load_state_dict(checkpoint["ema_student_head"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["epoch"], checkpoint["step"]


@torch.no_grad()
def validate(args, distiller, loader, device, ptdtype):
    student = unwrap_model(distiller.student_head)
    was_training = student.training
    student.eval()
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    pos_sum = torch.zeros(distiller.seq_len, device=device, dtype=torch.float64)
    pos_count = torch.zeros(distiller.seq_len, device=device, dtype=torch.float64)
    for batch_index, (images, classes) in enumerate(loader):
        if batch_index >= args.validation_batches:
            break
        images = images.to(device, non_blocking=True).contiguous(
            memory_format=torch.channels_last
        )
        classes = classes.to(device, non_blocking=True)
        real_latents = distiller.encode_real_latents(images)
        positions = torch.arange(distiller.seq_len, device=device)
        with torch.amp.autocast("cuda", dtype=ptdtype):
            prediction, target, diagnostics = distiller.paired_real_prefix(
                classes, real_latents, positions
            )
            loss, logs = distiller.paired_loss(prediction, target, diagnostics)
        batch = classes.shape[0]
        sums += torch.tensor(
            [
                float(loss) * batch,
                float(logs["paired_cosine"]) * batch,
                float(logs["paired_chordal"]) * batch,
                batch,
            ],
            device=device,
            dtype=torch.float64,
        )
        pos_sum += logs["cosine_by_position"].double() * batch
        pos_count += batch
    dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    dist.all_reduce(pos_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(pos_count, op=dist.ReduceOp.SUM)
    count = sums[3].clamp_min(1.0)
    metrics = {
        "val_loss": sums[0] / count,
        "val_cosine": sums[1] / count,
        "val_chordal": sums[2] / count,
        "val_cosine_by_position": pos_sum / pos_count.clamp_min(1.0),
    }
    student.train(was_training)
    return metrics


def main(args):
    assert torch.cuda.is_available(), "Baked-CFG training requires CUDA."
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    oracle_checkpoint = load_oracle_checkpoint(args)
    rank, world_size, local_rank, device = init_distributed_mode()
    args.rank = rank
    args.world_size = world_size
    args.gpu = local_rank
    torch.manual_seed(args.global_seed * world_size + rank)

    os.makedirs(args.results_dir, exist_ok=True)
    logger = create_logger(args.results_dir if rank == 0 else None)
    logger.info(args)
    sha_holder = [file_sha256(args.oracle_ckpt) if rank == 0 else None]
    dist.broadcast_object_list(sha_holder, src=0)
    oracle_sha256 = sha_holder[0]
    metadata = oracle_metadata(args, oracle_checkpoint, oracle_sha256)
    logger.info(f"Oracle metadata: {metadata}")

    teacher = load_teacher(args, device, logger)
    oracle_head, student_head = build_heads(
        teacher, oracle_checkpoint, args.experiment, device
    )
    del oracle_checkpoint
    ema_student_head = copy.deepcopy(student_head).eval()
    requires_grad(ema_student_head, False)
    student_head = DDP(student_head, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(
        student_head.parameters(),
        lr=args.student_lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    start_epoch, train_steps = load_resume(
        args, student_head, ema_student_head, optimizer, metadata
    )
    distiller = BakedCFGDistiller(
        teacher=teacher,
        student_head=student_head,
        oracle_head=oracle_head,
        experiment=args.experiment,
        cfg_scale=args.cfg_scale,
        cfg_schedule=args.cfg_schedule,
        head_token_batch_size=args.head_token_batch_size,
    )
    ptdtype = {"none": torch.float32, "bf16": torch.bfloat16}[
        args.mixed_precision
    ]

    dataset, sampler, loader = create_loader(
        args, args.data_path, rank, world_size, training=True
    )
    validation_dataset = None
    validation_sampler = None
    validation_loader = None
    if args.validation_data_path:
        validation_dataset, validation_sampler, validation_loader = create_loader(
            args, args.validation_data_path, rank, world_size, training=False
        )
    writer = None
    if rank == 0 and args.tensorboard:
        writer = SummaryWriter(
            args.tensorboard_dir
            or os.path.join(args.results_dir, "tensorboard")
        )

    per_gpu_batch = args.global_batch_size // (world_size * args.grad_accum_steps)
    steps_per_epoch = len(dataset) // args.global_batch_size
    max_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    logger.info(
        f"Training Experiment {args.experiment.upper()} with {per_gpu_batch} "
        f"samples/GPU/microbatch for up to {max_steps} steps."
    )
    running = {}
    running_count = 0
    timer = time.time()

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        dataset.set_epoch(epoch)
        if validation_dataset is not None:
            validation_dataset.set_epoch(epoch)
            validation_sampler.set_epoch(epoch)
        iterator = iter(loader)
        completed = min(max(0, train_steps - epoch * steps_per_epoch), steps_per_epoch)
        for _ in range(completed * args.grad_accum_steps):
            try:
                next(iterator)
            except StopIteration:
                break
        epoch_steps = completed
        while epoch_steps < steps_per_epoch and train_steps < max_steps:
            optimizer.zero_grad(set_to_none=True)
            step_logs = {}
            completed_microbatches = 0
            for accum_index in range(args.grad_accum_steps):
                try:
                    images, classes = next(iterator)
                except StopIteration:
                    break
                completed_microbatches += 1
                images = images.to(device, non_blocking=True).contiguous(
                    memory_format=torch.channels_last
                )
                classes = classes.to(device, non_blocking=True)
                real_latents = distiller.encode_real_latents(images)
                positions = sample_positions(
                    distiller.seq_len, args.token_sample_size, device
                )
                sync = accum_index == args.grad_accum_steps - 1
                with ddp_sync_context(student_head, sync):
                    with torch.amp.autocast("cuda", dtype=ptdtype):
                        prediction, target, diagnostics = distiller.paired_real_prefix(
                            classes, real_latents, positions
                        )
                        loss, logs = distiller.paired_loss(
                            prediction, target, diagnostics
                        )
                    (loss / args.grad_accum_steps).backward()
                for key, value in logs.items():
                    if key == "cosine_by_position":
                        continue
                    step_logs[key] = step_logs.get(key, 0.0) + float(value)
            if completed_microbatches != args.grad_accum_steps:
                break
            student_grad = grad_norm(student_head.parameters(), device)
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    student_head.parameters(), args.max_grad_norm
                )
            optimizer.step()
            update_ema(
                ema_student_head,
                unwrap_model(student_head),
                decay=args.ema_decay,
            )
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
                        reduce_mean(
                            torch.tensor(value / running_count, device=device)
                        )
                    )
                    for key, value in running.items()
                }
                logger.info(
                    f"(step={train_steps:07d}) "
                    + ", ".join(
                        f"{key}: {value:.6f}"
                        for key, value in sorted(reduced.items())
                    )
                    + f", steps/s: {running_count / max(elapsed, 1e-6):.3f}"
                )
                if writer is not None:
                    for key, value in reduced.items():
                        writer.add_scalar(f"train/{key}", value, train_steps)
                    writer.add_scalar(
                        "train/lr", optimizer.param_groups[0]["lr"], train_steps
                    )
                    writer.add_scalar(
                        "train/gpu_mem_gb",
                        torch.cuda.max_memory_allocated() / 1024**3,
                        train_steps,
                    )
                running = {}
                running_count = 0
                timer = time.time()

            if (
                validation_loader is not None
                and args.validate_every > 0
                and train_steps % args.validate_every == 0
            ):
                metrics = validate(args, distiller, validation_loader, device, ptdtype)
                logger.info(
                    f"Validation step {train_steps}: loss={float(metrics['val_loss']):.6f}, "
                    f"cosine={float(metrics['val_cosine']):.6f}, "
                    f"chordal={float(metrics['val_chordal']):.6f}"
                )
                if writer is not None:
                    for key in ("val_loss", "val_cosine", "val_chordal"):
                        writer.add_scalar(f"validation/{key}", metrics[key], train_steps)
                    curve = metrics["val_cosine_by_position"].cpu()
                    for pos, value in enumerate(curve):
                        writer.add_scalar(
                            f"validation/cosine_position/{pos:03d}", value, train_steps
                        )

            if (
                rank == 0
                and args.ckpt_every > 0
                and train_steps % args.ckpt_every == 0
            ):
                save_checkpoint(
                    args,
                    epoch,
                    train_steps,
                    student_head,
                    ema_student_head,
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
                student_head,
                ema_student_head,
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
    parser.add_argument("--oracle-ckpt", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--teacher-no-ema", action="store_true")
    parser.add_argument("--experiment", choices=["a", "b"], required=True)
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--validation-data-path", type=str, default="")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--global-batch-size", type=int, default=512)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--student-lr", type=float, default=2e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--cfg-scale", type=float, default=4.6)
    parser.add_argument(
        "--cfg-schedule", choices=["linear", "constant"], default="linear"
    )
    parser.add_argument(
        "--token-sample-size",
        type=int,
        default=-1,
        help="Positions supervised per image; <=0 uses all 256.",
    )
    parser.add_argument("--head-token-batch-size", type=int, default=16384)
    parser.add_argument("--mixed-precision", choices=["none", "bf16"], default="bf16")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--ckpt-every", type=int, default=1000)
    parser.add_argument("--keep-freq", type=int, default=5)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--validation-batch-size", type=int, default=8)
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
