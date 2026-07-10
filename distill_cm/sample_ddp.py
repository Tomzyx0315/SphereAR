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
from distill_cm.distiller import SphereARSCMDistiller
from distill_cm.heads import AdaptiveWeighting, LinearFlowConsistencyHead, SCMModules


def safe_path_part(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")


def checkpoint_string(path):
    ckpt_path = Path(path)
    parent = safe_path_part(ckpt_path.parent.name)
    stem = safe_path_part(ckpt_path.stem)
    return f"{parent}-{stem}" if parent else stem


def create_npz_from_sample_folder(sample_dir, num=50_000, keep_pngs=False):
    samples = []
    for i in tqdm(range(num), desc="Building .npz file from samples"):
        sample_pil = Image.open(f"{sample_dir}/{i:06d}.png")
        sample_np = np.asarray(sample_pil).astype(np.uint8)
        samples.append(sample_np)
    samples = np.stack(samples)
    assert samples.shape == (num, samples.shape[1], samples.shape[2], 3)
    npz_path = f"{sample_dir}.npz"
    np.savez(npz_path, arr_0=samples)
    print(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
    if not keep_pngs:
        shutil.rmtree(sample_dir)
    return npz_path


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


def checkpoint_arg(checkpoint, name, default):
    ckpt_args = checkpoint.get("args", None)
    if ckpt_args is not None and hasattr(ckpt_args, name):
        return getattr(ckpt_args, name)
    return default


def build_scm_modules(teacher, checkpoint, device):
    guidance_mode = checkpoint_arg(checkpoint, "guidance_mode", "flexible")
    if guidance_mode not in ("fixed", "flexible"):
        raise ValueError(f"Unknown checkpoint guidance_mode: {guidance_mode}")
    head = LinearFlowConsistencyHead(
        teacher.head,
        time_factor=checkpoint_arg(checkpoint, "head_time_factor", 8.0),
        guidance_embedding_size=checkpoint_arg(
            checkpoint,
            "guidance_embedding_size",
            256,
        ),
        guidance_time_factor=checkpoint_arg(checkpoint, "guidance_time_factor", 8.0),
        use_guidance_embedding=guidance_mode == "flexible",
        adaptive_double_norm=not checkpoint_arg(
            checkpoint,
            "no_adaptive_double_norm",
            False,
        ),
    ).to(device)
    head.load_state_dict(checkpoint["scm_head"], strict=True)
    weighting = AdaptiveWeighting(
        hidden_size=checkpoint_arg(checkpoint, "weight_hidden_size", 128),
        embedding_size=checkpoint_arg(checkpoint, "weight_embedding_size", 128),
        time_factor=checkpoint_arg(checkpoint, "weight_time_factor", 1.0),
        log_weight_clamp=checkpoint_arg(checkpoint, "log_weight_clamp", 10.0),
    ).to(device)
    modules = SCMModules(head, weighting).to(device)
    modules.eval()
    requires_grad(modules, False)
    return modules


def main(args):
    assert torch.cuda.is_available(), "DDP sampling requires CUDA."
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    torch.cuda.set_device(device)
    seed = args.seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)

    teacher = load_teacher(args, device)
    checkpoint = torch.load(args.distill_ckpt, map_location="cpu", weights_only=False)
    scm_modules = build_scm_modules(teacher, checkpoint, device)
    guidance_mode = checkpoint_arg(checkpoint, "guidance_mode", "flexible")
    fixed_guidance_scale = checkpoint_arg(checkpoint, "fixed_guidance_scale", 2.0)
    if guidance_mode == "fixed":
        cfg_scale = fixed_guidance_scale
        cfg_schedule = "fixed"
    else:
        cfg_scale = args.cfg_scale
        cfg_schedule = args.cfg_schedule
    if rank == 0:
        if guidance_mode == "fixed":
            print(
                "Sampling fixed-guidance sCD checkpoint with "
                f"fixed_guidance_scale={fixed_guidance_scale}; "
                "--cfg-scale/--cfg-schedule are ignored."
            )
        else:
            print(
                f"Sampling sCD checkpoint with cfg_scale={cfg_scale}, "
                f"cfg_schedule={cfg_schedule}, sampling_steps={args.sampling_steps}, "
                f"mid_t={args.mid_t}"
            )

    distiller = SphereARSCMDistiller(
        teacher=teacher,
        scm_modules=scm_modules,
        target_head=scm_modules.head,
        cfg_scale=cfg_scale,
        cfg_schedule=args.cfg_schedule,
        guidance_mode=guidance_mode,
        fixed_guidance_scale=fixed_guidance_scale,
    )

    model_string_name = args.model.replace("/", "-")
    ckpt_string_name = checkpoint_string(args.distill_ckpt)
    if guidance_mode == "fixed":
        cfg_tag = f"fixedcfg-{fixed_guidance_scale}-"
    else:
        cfg_tag = f"cfg-{cfg_scale}-{cfg_schedule}-" if cfg_scale > 1.0 else ""
    folder_name = (
        f"{model_string_name}-scd-{ckpt_string_name}-size-{args.image_size}-"
        f"{cfg_tag}seed-{args.seed}-n-{args.num_fid_samples}"
    )
    if args.teacher_no_ema:
        folder_name += "-teacher-noema"
    if args.sample_name:
        folder_name = safe_path_part(args.sample_name)
    sample_folder_dir = f"{args.sample_dir}/{folder_name}"

    if os.path.isfile(sample_folder_dir + ".npz"):
        if rank == 0:
            print(f"Found {sample_folder_dir}.npz, skipping sampling.")
        dist.barrier()
        dist.destroy_process_group()
        return
    if rank == 0:
        os.makedirs(sample_folder_dir, exist_ok=True)
        print(f"Saving .png samples at {sample_folder_dir}")
    dist.barrier()

    n = args.per_proc_batch_size
    global_batch_size = n * dist.get_world_size()
    total_samples = int(
        math.ceil(args.num_fid_samples / global_batch_size) * global_batch_size
    )
    if rank == 0:
        print(f"Total number of images that will be sampled: {total_samples}")
    samples_needed_this_gpu = total_samples // dist.get_world_size()
    iterations = samples_needed_this_gpu // n
    total = 0
    start_time = time.time()
    precision = {"none": None, "bf16": torch.bfloat16}[args.mixed_precision]

    for _ in tqdm(range(iterations), desc="Sampling"):
        class_id = torch.randint(0, args.num_classes, (n,), device=device)
        if precision is None:
            latents = distiller.generate_latents_autoregressive(
                class_id,
                sampling_steps=args.sampling_steps,
                mid_t=args.mid_t,
            )
            samples = distiller.decode_latents(latents)
        else:
            with torch.amp.autocast("cuda", dtype=precision):
                latents = distiller.generate_latents_autoregressive(
                    class_id,
                    sampling_steps=args.sampling_steps,
                    mid_t=args.mid_t,
                )
                samples = distiller.decode_latents(latents)
        samples = (
            torch.clamp(127.5 * samples + 128.0, 0, 255)
            .permute(0, 2, 3, 1)
            .to("cpu", dtype=torch.uint8)
            .numpy()
        )
        for i, sample in enumerate(samples):
            index = i * dist.get_world_size() + rank + total
            Image.fromarray(sample).save(f"{sample_folder_dir}/{index:06d}.png")
        total += global_batch_size
        print(
            f"Rank {rank} sampled {total} images, cost {time.time() - start_time:.2f}s"
        )

    dist.barrier()
    if rank == 0 and args.to_npz:
        create_npz_from_sample_folder(
            sample_folder_dir, args.num_fid_samples, keep_pngs=args.keep_pngs
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = get_model_args()
    parser.add_argument("--teacher-ckpt", type=str, required=True)
    parser.add_argument("--teacher-no-ema", action="store_true")
    parser.add_argument("--distill-ckpt", type=str, required=True)
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--sample-name", type=str, default="")
    parser.add_argument("--per-proc-batch-size", type=int, default=32)
    parser.add_argument("--num-fid-samples", type=int, default=50000)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    parser.add_argument(
        "--cfg-schedule",
        type=str,
        default="linear",
        choices=["linear", "constant"],
    )
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--sampling-steps", type=int, default=2, choices=[1, 2])
    parser.add_argument("--mid-t", type=float, default=0.33729546931572085)
    parser.add_argument(
        "--mixed-precision", type=str, default="bf16", choices=["none", "bf16"]
    )
    parser.add_argument("--to-npz", action="store_true")
    parser.add_argument("--keep-pngs", action="store_true")
    main(parser.parse_args())
