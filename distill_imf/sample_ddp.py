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
from distill_imf.distiller import SphereARMeanFlowTrainer
from distill_imf.heads import MeanFlowHead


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


def load_checkpoint(args, model, meanflow_head):
    checkpoint = torch.load(args.imf_ckpt, map_location="cpu", weights_only=False)
    use_ema = not args.no_ema
    if use_ema and "ema_model" in checkpoint and "ema_meanflow_head" in checkpoint:
        model_state = checkpoint["ema_model"]
        head_state = checkpoint["ema_meanflow_head"]
    else:
        if use_ema:
            print("EMA weights not found; falling back to online weights.")
        model_state = checkpoint["model"]
        head_state = checkpoint["meanflow_head"]
    model.load_state_dict(model_state, strict=True)
    meanflow_head.load_state_dict(head_state, strict=True)
    return use_ema and "ema_model" in checkpoint and "ema_meanflow_head" in checkpoint


def main(args):
    assert torch.cuda.is_available(), "DDP sampling requires CUDA."
    if args.num_sampling_steps < 1:
        raise ValueError("--num-sampling-steps must be >= 1.")
    if not (0.0 <= args.sample_t_min < args.sample_t_max <= 1.0):
        raise ValueError("--sample-t-min/max must satisfy 0 <= min < max <= 1.")

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    torch.cuda.set_device(device)
    seed = args.seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.set_grad_enabled(False)

    model = create_model(args, device)
    meanflow_head = MeanFlowHead(model.head).to(device)
    used_ema = load_checkpoint(args, model, meanflow_head)
    model.eval()
    meanflow_head.eval()
    requires_grad(model, False)
    requires_grad(meanflow_head, False)

    trainer = SphereARMeanFlowTrainer(
        model=model,
        meanflow_head=meanflow_head,
        sample_omega=args.sample_omega,
        sample_t_min=args.sample_t_min,
        sample_t_max=args.sample_t_max,
    )
    trainer.eval()

    model_string_name = args.model.replace("/", "-")
    ckpt_string_name = checkpoint_string(args.imf_ckpt)
    folder_name = (
        f"{model_string_name}-imf-{ckpt_string_name}-size-{args.image_size}-"
        f"omega-{args.sample_omega}-interval-{args.sample_t_min}-{args.sample_t_max}-"
        f"steps-{args.num_sampling_steps}-seed-{args.seed}-n-{args.num_fid_samples}"
    )
    folder_name += "-ema" if used_ema else "-online"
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
        print(
            f"iMF sampling: steps={args.num_sampling_steps}, "
            f"omega={args.sample_omega}, "
            f"interval=[{args.sample_t_min}, {args.sample_t_max}], "
            f"weights={'EMA' if used_ema else 'online'}"
        )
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
    precision = None if args.mixed_precision == "none" else torch.bfloat16

    for _ in tqdm(range(iterations), desc="Sampling"):
        class_id = torch.randint(0, args.num_classes, (n,), device=device)
        context = (
            torch.amp.autocast("cuda", dtype=precision)
            if precision is not None
            else torch.no_grad()
        )
        with context:
            latents = trainer.generate_latents_autoregressive(
                class_id, num_steps=args.num_sampling_steps
            )
            samples = trainer.decode_latents(latents)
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
    parser.add_argument("--imf-ckpt", type=str, required=True)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument(
        "--compile-model",
        action="store_true",
        help="Keep SphereAR torch.compile decorators active during iMF sampling.",
    )
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--sample-name", type=str, default="")
    parser.add_argument("--per-proc-batch-size", type=int, default=32)
    parser.add_argument("--num-fid-samples", type=int, default=50000)
    parser.add_argument("--sample-omega", type=float, default=7.5)
    parser.add_argument("--sample-t-min", type=float, default=0.4)
    parser.add_argument("--sample-t-max", type=float, default=0.65)
    parser.add_argument("--num-sampling-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument(
        "--mixed-precision", type=str, default="bf16", choices=["none", "bf16"]
    )
    parser.add_argument("--to-npz", action="store_true")
    parser.add_argument("--keep-pngs", action="store_true")
    main(parser.parse_args())
