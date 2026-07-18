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
from distill_baked_cfg.distiller import BAKED_CFG_MODE, BakedCFGDistiller
from distill_baked_cfg.heads import BakedCFGHead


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


def safe_path_part(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")


def create_npz_from_sample_folder(sample_dir, num=50_000, keep_pngs=False):
    samples = []
    for index in tqdm(range(num), desc="Building .npz file from samples"):
        sample = np.asarray(
            Image.open(f"{sample_dir}/{index:06d}.png"), dtype=np.uint8
        )
        samples.append(sample)
    samples = np.stack(samples)
    npz_path = f"{sample_dir}.npz"
    np.savez(npz_path, arr_0=samples)
    if not keep_pngs:
        shutil.rmtree(sample_dir)
    return npz_path


def apply_checkpoint_architecture(args, checkpoint):
    saved_args = checkpoint.get("args")
    if saved_args is None:
        raise KeyError("Baked-CFG checkpoint is missing args metadata.")
    for field in ARCHITECTURE_FIELDS:
        if hasattr(saved_args, field):
            setattr(args, field, getattr(saved_args, field))
    if not args.teacher_ckpt:
        args.teacher_ckpt = getattr(saved_args, "teacher_ckpt", "")
    if not args.teacher_ckpt:
        raise ValueError(
            "--teacher-ckpt is required and absent from checkpoint metadata."
        )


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
    assert torch.cuda.is_available(), "Baked-CFG sampling requires CUDA."
    checkpoint = torch.load(args.baked_ckpt, map_location="cpu", weights_only=False)
    if checkpoint.get("baked_cfg_mode") != BAKED_CFG_MODE:
        raise ValueError(f"{args.baked_ckpt} is not a paired baked-CFG checkpoint.")
    apply_checkpoint_architecture(args, checkpoint)
    experiment = checkpoint.get("experiment")
    if experiment not in ("a", "b"):
        raise ValueError(f"Unknown baked-CFG experiment {experiment!r}.")
    oracle_metadata = checkpoint.get("oracle", {})
    cfg_scale = oracle_metadata.get("cfg_scale")
    cfg_schedule = oracle_metadata.get("cfg_schedule")
    if cfg_scale is None or cfg_schedule is None:
        raise KeyError("Baked checkpoint is missing CFG metadata.")

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    torch.manual_seed(args.seed * dist.get_world_size() + rank)
    torch.set_grad_enabled(False)

    teacher = load_teacher(args, device)
    student = BakedCFGHead(teacher.head, experiment).to(device)
    state_key = "student_head" if args.no_ema else "ema_student_head"
    if state_key not in checkpoint:
        raise KeyError(f"Baked checkpoint is missing {state_key}.")
    student.load_state_dict(checkpoint[state_key], strict=True)
    student.eval()
    distiller = BakedCFGDistiller(
        teacher=teacher,
        student_head=student,
        oracle_head=None,
        experiment=experiment,
        cfg_scale=cfg_scale,
        cfg_schedule=cfg_schedule,
    )

    checkpoint_name = safe_path_part(Path(args.baked_ckpt).stem)
    folder_name = (
        f"{args.model}-baked-cfg-{experiment}-{checkpoint_name}-"
        f"cfg-{cfg_scale}-{cfg_schedule}-seed-{args.seed}-n-{args.num_fid_samples}"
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
    global_batch = local_batch * dist.get_world_size()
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
            index = total + index_in_batch * dist.get_world_size() + rank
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
            sample_dir, args.num_fid_samples, keep_pngs=args.keep_pngs
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = get_model_args()
    parser.add_argument("--baked-ckpt", type=str, required=True)
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--teacher-no-ema", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--sample-name", type=str, default="")
    parser.add_argument("--per-proc-batch-size", type=int, default=32)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument(
        "--mixed-precision", choices=["none", "bf16"], default="bf16"
    )
    parser.add_argument("--to-npz", action="store_true")
    parser.add_argument("--keep-pngs", action="store_true")
    parser.add_argument("--compile-model", action="store_true")
    main(parser.parse_args())
