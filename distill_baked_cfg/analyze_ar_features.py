import copy
import hashlib
import json
import os
import sys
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
from torch.utils.data import DataLoader, Subset

from SphereAR.dataset import build_dataset
from SphereAR.model import create_model, get_model_args
from SphereAR.utils import requires_grad
from distill_baked_cfg.distiller import (
    BAKED_CFG_MODE,
    ORACLE_NORMALIZATION_ORDER,
    BakedCFGDistiller,
)
from distill_baked_cfg.feature_diagnostics import (
    PositionMoments,
    StreamingPCA,
    evenly_spaced_positions,
    feature_metric_values,
    region_means,
    tensor_tree_to_python,
)
from distill_baked_cfg.heads import BakedCFGHead, EXPERIMENT_B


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


def file_sha256(path, chunk_size=8 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def apply_checkpoint_metadata(args, checkpoint):
    if checkpoint.get("baked_cfg_mode") != BAKED_CFG_MODE:
        raise ValueError(f"{args.baked_ckpt} is not a paired baked-CFG checkpoint.")
    if checkpoint.get("experiment") != EXPERIMENT_B:
        raise ValueError("AR feature diagnostics require an Experiment-B checkpoint.")
    saved_args = checkpoint.get("args")
    if saved_args is None:
        raise KeyError("Baked checkpoint is missing args metadata.")
    for field in ARCHITECTURE_FIELDS:
        if hasattr(saved_args, field):
            setattr(args, field, getattr(saved_args, field))
    if not args.teacher_ckpt:
        args.teacher_ckpt = getattr(saved_args, "teacher_ckpt", "")
    if not args.teacher_ckpt:
        raise ValueError("Teacher checkpoint is absent from CLI and checkpoint metadata.")

    oracle = checkpoint.get("oracle", {})
    required = (
        "path",
        "sha256",
        "normalization_order",
        "shared_noise",
        "cfg_scale",
        "cfg_schedule",
    )
    missing = [key for key in required if key not in oracle]
    if missing:
        raise KeyError(f"Baked checkpoint oracle metadata is missing {missing}.")
    if oracle["normalization_order"] != ORACLE_NORMALIZATION_ORDER:
        raise ValueError(
            f"Unexpected oracle normalization order {oracle['normalization_order']!r}."
        )
    if oracle["shared_noise"] is not True:
        raise ValueError("Experiment-B oracle metadata does not guarantee shared noise.")
    if not os.path.isfile(oracle["path"]):
        raise FileNotFoundError(f"Oracle checkpoint not found: {oracle['path']}")
    return oracle


def load_teacher(args, device):
    teacher = create_model(args, device)
    checkpoint = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    if "ema" in checkpoint and not args.teacher_no_ema:
        state = checkpoint["ema"]
        weight_source = "ema"
    elif "model" in checkpoint:
        state = checkpoint["model"]
        weight_source = "model"
    else:
        raise ValueError(f"Cannot find model weights in {args.teacher_ckpt}")
    teacher.load_state_dict(state, strict=True)
    teacher.eval()
    requires_grad(teacher, False)
    return teacher, weight_source


def build_loader(args, rank, world_size):
    dataset_args = copy.copy(args)
    dataset_args.data_path = args.data_path
    dataset = build_dataset(dataset_args)
    dataset.set_epoch(0)
    dataset.set_aug_ratio(0.0)
    total = len(dataset) if args.max_samples <= 0 else min(args.max_samples, len(dataset))
    indices = list(range(rank, total, world_size))
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.per_proc_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return loader, total


def summarize_moments(finalized):
    summary = {}
    per_position = {}
    for name, values in finalized.items():
        mean = values["mean"].cpu()
        std = values["std"].cpu()
        summary[name] = {
            "mean": float(values["global_mean"]),
            "std": float(values["global_std"]),
            "region_means": region_means(mean),
        }
        per_position[name] = {"mean": mean, "std": std}
    return summary, per_position


def main(args):
    assert torch.cuda.is_available(), "AR feature diagnostics require CUDA."
    checkpoint = torch.load(args.baked_ckpt, map_location="cpu", weights_only=False)
    oracle_metadata = apply_checkpoint_metadata(args, checkpoint)

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.manual_seed(args.seed * world_size + rank)
    torch.set_grad_enabled(False)

    oracle_sha = None
    oracle_hash_error = None
    if rank == 0 and not args.skip_oracle_hash:
        oracle_sha = file_sha256(oracle_metadata["path"])
        if oracle_sha != oracle_metadata["sha256"]:
            oracle_hash_error = (
                "Oracle checkpoint SHA256 does not match Experiment-B metadata: "
                f"{oracle_sha} != {oracle_metadata['sha256']}."
            )
    hash_holder = [oracle_sha, oracle_hash_error]
    dist.broadcast_object_list(hash_holder, src=0)
    oracle_sha, oracle_hash_error = hash_holder
    if oracle_hash_error is not None:
        raise ValueError(oracle_hash_error)

    teacher, teacher_weight_source = load_teacher(args, device)
    student = BakedCFGHead(teacher.head, EXPERIMENT_B).to(device)
    state_key = "student_head" if args.no_ema else "ema_student_head"
    if state_key not in checkpoint:
        raise KeyError(f"Baked checkpoint is missing {state_key}.")
    student.load_state_dict(checkpoint[state_key], strict=True)
    student.eval()

    distiller = BakedCFGDistiller(
        teacher=teacher,
        student_head=student,
        oracle_head=None,
        experiment=EXPERIMENT_B,
        cfg_scale=oracle_metadata["cfg_scale"],
        cfg_schedule=oracle_metadata["cfg_schedule"],
    )
    loader, requested_samples = build_loader(args, rank, world_size)
    seq_len = distiller.seq_len
    feature_dim = student.condition_dim
    moments = PositionMoments(seq_len, device)
    pca = StreamingPCA(feature_dim, device)
    pca_positions = evenly_spaced_positions(
        seq_len, args.pca_positions_per_image, device
    )
    precision = {"none": torch.float32, "bf16": torch.bfloat16}[
        args.mixed_precision
    ]

    processed = 0
    for batch_index, (images, classes) in enumerate(loader):
        images = images.to(device, non_blocking=True).contiguous(
            memory_format=torch.channels_last
        )
        classes = classes.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=precision):
            real_latents = distiller.encode_real_latents(images)
            conditions = distiller.real_prefix_conditions(classes, real_latents)
            cond = conditions[0]
            uncond = conditions[1]
            batch = cond.shape[0]
            scales = distiller.cfg_at_positions(
                torch.arange(seq_len, device=device), dtype=torch.float32
            )
            scales = scales.view(1, seq_len).expand(batch, seq_len).reshape(-1)
            fused = student.fused_condition(
                cond.reshape(-1, feature_dim),
                scales,
                uncond.reshape(-1, feature_dim),
            ).view(batch, seq_len, feature_dim)

        moments.update(feature_metric_values(cond, uncond, fused))
        pca.update((uncond - cond)[:, pca_positions, :])
        processed += images.shape[0]
        if rank == 0 and args.log_every > 0 and (batch_index + 1) % args.log_every == 0:
            print(f"Rank 0 processed {processed} local samples")

    processed_tensor = torch.tensor(processed, device=device, dtype=torch.long)
    dist.all_reduce(processed_tensor)
    moments.all_reduce_(dist)
    pca.all_reduce_(dist)

    if rank == 0:
        finalized = moments.finalize()
        summary, per_position = summarize_moments(finalized)
        pca_result = pca.finalize()
        report = {
            "metadata": {
                "baked_checkpoint": os.path.abspath(args.baked_ckpt),
                "baked_checkpoint_epoch": checkpoint.get("epoch"),
                "baked_checkpoint_step": checkpoint.get("step"),
                "baked_weight_source": state_key,
                "teacher_checkpoint": os.path.abspath(args.teacher_ckpt),
                "teacher_weight_source": teacher_weight_source,
                "oracle_checkpoint": oracle_metadata["path"],
                "oracle_sha256": oracle_sha or oracle_metadata["sha256"],
                "oracle_hash_verified": not args.skip_oracle_hash,
                "normalization_order": oracle_metadata["normalization_order"],
                "shared_noise": oracle_metadata["shared_noise"],
                "cfg_scale": oracle_metadata["cfg_scale"],
                "cfg_schedule": oracle_metadata["cfg_schedule"],
                "requested_samples": requested_samples,
                "processed_samples": int(processed_tensor.item()),
                "world_size": world_size,
                "per_proc_batch_size": args.per_proc_batch_size,
                "mixed_precision": args.mixed_precision,
                "seq_len": seq_len,
                "feature_dim": feature_dim,
                "pca_positions": pca_positions.cpu(),
            },
            "summary": summary,
            "per_position": per_position,
            "null_delta_pca": pca_result,
        }
        os.makedirs(args.output_dir, exist_ok=True)
        stem = args.output_name
        tensor_path = os.path.join(args.output_dir, f"{stem}.pt")
        json_path = os.path.join(args.output_dir, f"{stem}.json")
        torch.save(report, tensor_path)
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(tensor_tree_to_python(report), handle, indent=2)
        print(f"Saved tensor diagnostics to {tensor_path}")
        print(f"Saved JSON diagnostics to {json_path}")
        print(json.dumps(tensor_tree_to_python(summary), indent=2))
        print(
            "PCA components for 90/95/99% variance: "
            f"{pca_result['components_90']}/"
            f"{pca_result['components_95']}/"
            f"{pca_result['components_99']}"
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = get_model_args()
    parser.add_argument("--baked-ckpt", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--teacher-no-ema", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--output-name", type=str, default="ar_feature_diagnostics")
    parser.add_argument("--max-samples", type=int, default=4096)
    parser.add_argument("--per-proc-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--pca-positions-per-image", type=int, default=32)
    parser.add_argument("--mixed-precision", choices=["none", "bf16"], default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--skip-oracle-hash", action="store_true")
    parser.add_argument("--compile-model", action="store_true")
    main(parser.parse_args())
