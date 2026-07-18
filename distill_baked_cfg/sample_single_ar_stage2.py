import hashlib
import math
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
from distill_baked_cfg.single_ar_stage2 import (
    SINGLE_AR_STAGE2_MODE,
    SingleARStage2Student,
)
from distill_baked_cfg.stage2_distiller import SingleARStage2Distiller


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
    if checkpoint.get("single_ar_mode") != SINGLE_AR_STAGE2_MODE:
        raise ValueError("Sampling checkpoint is not a Stage-2 single-AR model.")
    saved_args = checkpoint.get("args")
    if saved_args is None:
        raise KeyError("Stage-2 checkpoint is missing args metadata.")
    for field in ARCHITECTURE_FIELDS:
        if hasattr(saved_args, field):
            setattr(args, field, getattr(saved_args, field))
    upstream = checkpoint.get("upstream", {})
    required = (
        "teacher_checkpoint",
        "teacher_sha256",
        "teacher_weight_source",
        "baked_checkpoint",
        "baked_sha256",
        "baked_weight_source",
        "cfg_scale",
        "cfg_schedule",
        "adapter_dim",
        "prompt_hidden_dim",
        "readout_hidden_dim",
        "readout_depth",
        "readout_expansion",
    )
    missing = [key for key in required if key not in upstream]
    if missing:
        raise KeyError(f"Stage-2 upstream metadata is missing {missing}.")
    for key in ("teacher_checkpoint", "baked_checkpoint"):
        if not os.path.isfile(upstream[key]):
            raise FileNotFoundError(upstream[key])
    return upstream


def load_teacher(args, upstream, device):
    teacher = create_model(args, device)
    checkpoint = torch.load(
        upstream["teacher_checkpoint"], map_location="cpu", weights_only=False
    )
    source = upstream["teacher_weight_source"]
    if source not in checkpoint:
        raise KeyError(f"Teacher checkpoint is missing bound weight source {source!r}.")
    teacher.load_state_dict(checkpoint[source], strict=True)
    teacher.eval()
    requires_grad(teacher, False)
    return teacher


def main(args):
    assert torch.cuda.is_available(), "Stage-2 sampling requires CUDA."
    checkpoint = torch.load(args.stage2_ckpt, map_location="cpu", weights_only=False)
    upstream = apply_checkpoint_metadata(args, checkpoint)
    baked_checkpoint = torch.load(
        upstream["baked_checkpoint"], map_location="cpu", weights_only=False
    )
    if baked_checkpoint.get("baked_cfg_mode") != BAKED_CFG_MODE:
        raise ValueError("Stage-2 upstream baked checkpoint is invalid.")
    if baked_checkpoint.get("experiment") != EXPERIMENT_B:
        raise ValueError("Stage-2 upstream checkpoint is not Experiment B.")

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.manual_seed(args.seed * world_size + rank)
    torch.set_grad_enabled(False)

    hash_error = None
    if rank == 0:
        for path_key, sha_key in (
            ("teacher_checkpoint", "teacher_sha256"),
            ("baked_checkpoint", "baked_sha256"),
        ):
            actual = file_sha256(upstream[path_key])
            if actual != upstream[sha_key]:
                hash_error = (
                    f"{path_key} SHA256 does not match the Stage-2 checkpoint: "
                    f"{actual} != {upstream[sha_key]}."
                )
                break
    holder = [hash_error]
    dist.broadcast_object_list(holder, src=0)
    if holder[0] is not None:
        raise ValueError(holder[0])

    teacher = load_teacher(args, upstream, device)
    baked_head = BakedCFGHead(teacher.head, EXPERIMENT_B).to(device)
    baked_head.load_state_dict(
        baked_checkpoint[upstream["baked_weight_source"]], strict=True
    )
    baked_head.eval()
    requires_grad(baked_head, False)
    student = SingleARStage2Student(
        baked_head.condition_dim,
        len(teacher.layers),
        teacher.h * teacher.w,
        upstream["adapter_dim"],
        upstream["prompt_hidden_dim"],
        upstream["readout_hidden_dim"],
        upstream["readout_depth"],
        upstream["readout_expansion"],
    ).to(device)
    student_key = "student" if args.no_ema else "ema_student"
    if student_key not in checkpoint:
        raise KeyError(f"Stage-2 checkpoint is missing {student_key}.")
    student.load_state_dict(checkpoint[student_key], strict=True)
    student.eval()
    distiller = SingleARStage2Distiller(
        teacher,
        student,
        baked_head,
        oracle_head=None,
        cfg_scale=upstream["cfg_scale"],
        cfg_schedule=upstream["cfg_schedule"],
    )

    checkpoint_name = safe_path_part(Path(args.stage2_ckpt).stem)
    folder_name = (
        f"{args.model}-single-ar-stage2-{checkpoint_name}-"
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
    parser.add_argument("--stage2-ckpt", type=str, required=True)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--sample-name", type=str, default="")
    parser.add_argument("--per-proc-batch-size", type=int, default=16)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--mixed-precision", choices=["none", "bf16"], default="bf16")
    parser.add_argument("--to-npz", action="store_true")
    parser.add_argument("--keep-pngs", action="store_true")
    parser.add_argument("--compile-model", action="store_true")
    main(parser.parse_args())
