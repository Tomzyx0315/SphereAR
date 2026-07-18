import math
import hashlib
import os
import re
import shutil
import sys
import time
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
from tqdm import tqdm

from SphereAR.model import create_model, get_model_args
from SphereAR.utils import requires_grad
from distill_baked_cfg.distiller import BAKED_CFG_MODE
from distill_baked_cfg.heads import BakedCFGHead, EXPERIMENT_B
from distill_baked_cfg.null_probe import NULL_PROBE_MODE, NullResidualProbe
from distill_baked_cfg.null_probe_distiller import NullProbeDistiller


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


def safe_path_part(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")


def create_npz_from_sample_folder(sample_dir, num=50_000, keep_pngs=False):
    samples = np.stack(
        [
            np.asarray(Image.open(f"{sample_dir}/{index:06d}.png"), dtype=np.uint8)
            for index in tqdm(range(num), desc="Building .npz")
        ]
    )
    npz_path = f"{sample_dir}.npz"
    np.savez(npz_path, arr_0=samples)
    if not keep_pngs:
        shutil.rmtree(sample_dir)
    return npz_path


def apply_checkpoint_metadata(args, checkpoint):
    if checkpoint.get("single_ar_mode") != NULL_PROBE_MODE:
        raise ValueError("Sampling checkpoint is not a Stage-1 null probe.")
    saved_args = checkpoint.get("args")
    if saved_args is None:
        raise KeyError("Stage-1 checkpoint is missing args metadata.")
    for field in ARCHITECTURE_FIELDS:
        if hasattr(saved_args, field):
            setattr(args, field, getattr(saved_args, field))
    if not args.teacher_ckpt:
        args.teacher_ckpt = getattr(saved_args, "teacher_ckpt", "")
    if not args.teacher_ckpt:
        raise ValueError("Teacher checkpoint is absent from CLI and metadata.")
    upstream = checkpoint.get("upstream", {})
    required = (
        "baked_checkpoint",
        "baked_weight_source",
        "cfg_scale",
        "cfg_schedule",
        "probe_hidden_dim",
        "probe_depth",
        "probe_expansion",
    )
    missing = [key for key in required if key not in upstream]
    if missing:
        raise KeyError(f"Stage-1 upstream metadata is missing {missing}.")
    if not os.path.isfile(upstream["baked_checkpoint"]):
        raise FileNotFoundError(upstream["baked_checkpoint"])
    return upstream


def load_teacher(args, device):
    teacher = create_model(args, device)
    checkpoint = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    if "ema" in checkpoint and not args.teacher_no_ema:
        state = checkpoint["ema"]
    elif "model" in checkpoint:
        state = checkpoint["model"]
    else:
        raise ValueError(f"Cannot find model weights in {args.teacher_ckpt}")
    teacher.load_state_dict(state, strict=True)
    teacher.eval()
    requires_grad(teacher, False)
    return teacher


def main(args):
    assert torch.cuda.is_available(), "Stage-1 sampling requires CUDA."
    checkpoint = torch.load(args.probe_ckpt, map_location="cpu", weights_only=False)
    upstream = apply_checkpoint_metadata(args, checkpoint)
    baked_checkpoint = torch.load(
        upstream["baked_checkpoint"], map_location="cpu", weights_only=False
    )
    if baked_checkpoint.get("baked_cfg_mode") != BAKED_CFG_MODE:
        raise ValueError("Stage-1 upstream B checkpoint is invalid.")
    if baked_checkpoint.get("experiment") != EXPERIMENT_B:
        raise ValueError("Stage-1 upstream checkpoint is not Experiment B.")

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.manual_seed(args.seed * world_size + rank)
    torch.set_grad_enabled(False)

    baked_hash_error = None
    if rank == 0:
        baked_sha = file_sha256(upstream["baked_checkpoint"])
        if baked_sha != upstream.get("baked_sha256"):
            baked_hash_error = (
                "Experiment-B SHA256 does not match the Stage-1 checkpoint: "
                f"{baked_sha} != {upstream.get('baked_sha256')}."
            )
    error_holder = [baked_hash_error]
    dist.broadcast_object_list(error_holder, src=0)
    if error_holder[0] is not None:
        raise ValueError(error_holder[0])

    teacher = load_teacher(args, device)
    baked_head = BakedCFGHead(teacher.head, EXPERIMENT_B).to(device)
    baked_key = upstream["baked_weight_source"]
    baked_head.load_state_dict(baked_checkpoint[baked_key], strict=True)
    baked_head.eval()
    requires_grad(baked_head, False)
    probe = NullResidualProbe(
        baked_head.condition_dim,
        teacher.h * teacher.w,
        upstream["probe_hidden_dim"],
        upstream["probe_depth"],
        upstream["probe_expansion"],
    ).to(device)
    probe_key = "null_probe" if args.no_ema else "ema_null_probe"
    if probe_key not in checkpoint:
        raise KeyError(f"Stage-1 checkpoint is missing {probe_key}.")
    probe.load_state_dict(checkpoint[probe_key], strict=True)
    probe.eval()
    distiller = NullProbeDistiller(
        teacher=teacher,
        null_probe=probe,
        baked_head=baked_head,
        oracle_head=None,
        cfg_scale=upstream["cfg_scale"],
        cfg_schedule=upstream["cfg_schedule"],
    )

    checkpoint_name = safe_path_part(Path(args.probe_ckpt).stem)
    folder_name = (
        f"{args.model}-single-ar-null-probe-{checkpoint_name}-"
        f"cfg-{upstream['cfg_scale']}-{upstream['cfg_schedule']}-"
        f"seed-{args.seed}-n-{args.num_fid_samples}"
    )
    if args.sample_name:
        folder_name = safe_path_part(args.sample_name)
    sample_dir = os.path.join(args.sample_dir, folder_name)
    if os.path.isfile(sample_dir + ".npz"):
        if rank == 0:
            print(f"Found {sample_dir}.npz, skipping sampling.")
        dist.destroy_process_group()
        return
    if rank == 0:
        os.makedirs(sample_dir, exist_ok=True)
    dist.barrier()

    local_batch = args.per_proc_batch_size
    global_batch = local_batch * world_size
    total_samples = math.ceil(args.num_fid_samples / global_batch) * global_batch
    iterations = total_samples // global_batch
    precision = {"none": torch.float32, "bf16": torch.bfloat16}[
        args.mixed_precision
    ]
    total = 0
    start = time.time()
    for _ in tqdm(range(iterations), desc="Sampling"):
        classes = torch.randint(0, args.num_classes, (local_batch,), device=device)
        with torch.amp.autocast("cuda", dtype=precision):
            latents = distiller.generate_latents_autoregressive(classes)
            samples = distiller.decode_latents(latents)
        samples = (
            torch.clamp(127.5 * samples + 128.0, 0, 255)
            .permute(0, 2, 3, 1)
            .to("cpu", dtype=torch.uint8)
            .numpy()
        )
        for index_in_batch, sample in enumerate(samples):
            index = total + index_in_batch * world_size + rank
            if index < args.num_fid_samples:
                Image.fromarray(sample).save(f"{sample_dir}/{index:06d}.png")
        total += global_batch
        if rank == 0:
            print(
                f"Sampled {min(total, args.num_fid_samples)} images in "
                f"{time.time() - start:.2f}s"
            )
    dist.barrier()
    if rank == 0 and args.to_npz:
        create_npz_from_sample_folder(
            sample_dir, args.num_fid_samples, args.keep_pngs
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = get_model_args()
    parser.add_argument("--probe-ckpt", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--teacher-no-ema", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--sample-name", type=str, default="")
    parser.add_argument("--per-proc-batch-size", type=int, default=32)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--mixed-precision", choices=["none", "bf16"], default="bf16")
    parser.add_argument("--to-npz", action="store_true")
    parser.add_argument("--keep-pngs", action="store_true")
    parser.add_argument("--compile-model", action="store_true")
    main(parser.parse_args())
