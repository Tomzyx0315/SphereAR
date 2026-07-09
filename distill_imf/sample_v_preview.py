import math
import os
import re
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from PIL import Image


def _identity_compile(fn=None, *args, **kwargs):
    if fn is None:
        return lambda inner_fn: inner_fn
    return fn


if "--compile-model" not in sys.argv:
    torch.compile = _identity_compile

from SphereAR.model import create_model, get_model_args
from SphereAR.utils import requires_grad
from distill_imf.heads import MeanFlowHead


def autocast_context(dtype):
    if dtype is None:
        return nullcontext()
    return torch.amp.autocast("cuda", dtype=dtype)


def save_image_grid(images, path):
    if not images:
        return
    count = len(images)
    height, width = images[0].shape[:2]
    cols = math.ceil(count**0.5)
    rows = math.ceil(count / cols)
    grid = Image.new("RGB", (cols * width, rows * height))
    for idx, image in enumerate(images):
        row, col = divmod(idx, cols)
        grid.paste(Image.fromarray(image), (col * width, row * height))
    grid.save(path)


def safe_path_part(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")


def read_checkpoint(args):
    return torch.load(args.imf_ckpt, map_location="cpu", weights_only=False)


def load_checkpoint(args, checkpoint, model, meanflow_head):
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


def _arg_was_set(name):
    return any(arg == name or arg.startswith(f"{name}=") for arg in sys.argv)


def _fill_model_args_from_checkpoint(args, checkpoint):
    train_args = checkpoint.get("args")
    if train_args is None:
        return
    for name in (
        "model",
        "image_size",
        "patch_size",
        "num_classes",
        "cls_token_num",
        "latent_dim",
        "diff_batch_mul",
        "grad_checkpointing",
        "vae_only",
    ):
        flag = "--" + name.replace("_", "-")
        if hasattr(train_args, name) and hasattr(args, name) and not _arg_was_set(flag):
            setattr(args, name, getattr(train_args, name))


@torch.no_grad()
def generate_latents_autoregressive_v_head(
    model,
    meanflow_head,
    class_id,
    num_steps=100,
    cfg_scale=1.0,
    normalize_each_step=False,
):
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")

    bsz = class_id.shape[0]
    use_cfg = cfg_scale != 1.0

    if use_cfg:
        null_class = torch.full_like(class_id, model.num_classes)
        ar_class = torch.cat([class_id, null_class], dim=0)
        model.enable_kv_cache(bsz * 2)
        class_tokens = model.cls_embedding(ar_class).view(
            bsz * 2, model.cls_token_num, -1
        )
    else:
        model.enable_kv_cache(bsz)
        class_tokens = model.cls_embedding(class_id).view(
            bsz, model.cls_token_num, -1
        )

    t_steps = torch.linspace(
        1.0,
        0.0,
        num_steps + 1,
        device=class_id.device,
        dtype=torch.float32,
    )

    latents = []
    last_pred = None
    for pos in range(model.h * model.w):
        if pos == 0:
            x = model.forward_model(class_tokens, 0, model.cls_token_num)
        else:
            ar_input = model.proj_in(last_pred)
            if use_cfg:
                ar_input = ar_input.repeat(2, 1, 1)
            x = model.forward_model(
                ar_input,
                pos + model.cls_token_num - 1,
                pos + model.cls_token_num,
            )

        pos_embed = model.pos_for_diff.weight[pos : pos + 1, :]
        if use_cfg:
            full_cond = x[:, -1:, :] + pos_embed
            full_cond = full_cond.view(-1, full_cond.shape[-1])
            cond = full_cond[:bsz]
            uncond = full_cond[bsz:]
        else:
            cond = x[:, -1:, :] + pos_embed
            cond = cond.view(-1, cond.shape[-1])

        z = torch.randn(
            bsz,
            model.latent_dim,
            device=class_id.device,
            dtype=cond.dtype,
        )
        for step_idx in range(num_steps):
            t = t_steps[step_idx]
            r = t_steps[step_idx + 1]
            dt = float(t.item() - r.item())
            t_batch = torch.full(
                (bsz,),
                float(t.item()),
                device=class_id.device,
                dtype=torch.float32,
            )
            if use_cfg:
                v_cond = meanflow_head(z, t_batch, None, cond, mode="v")
                v_uncond = meanflow_head(z, t_batch, None, uncond, mode="v")
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = meanflow_head(z, t_batch, None, cond, mode="v")

            z = z.float() - dt * v.float()
            if normalize_each_step:
                z = F.normalize(z, dim=-1) * (model.latent_dim**0.5)
            z = z.to(dtype=cond.dtype)

        pred = model.vae.normalize(z.view(bsz, 1, -1))
        latents.append(pred)
        last_pred = pred

    return torch.cat(latents, dim=1)


def main(args):
    assert torch.cuda.is_available(), "v-head preview requires CUDA."
    if args.preview_num <= 0:
        raise ValueError("--preview-num must be positive.")
    if args.preview_batch_size == 0:
        raise ValueError("--preview-batch-size must be positive or -1.")
    if args.num_v_steps < 1:
        raise ValueError("--num-v-steps must be >= 1.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_grad_enabled(False)

    checkpoint = read_checkpoint(args)
    _fill_model_args_from_checkpoint(args, checkpoint)

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.preview_seed)

    model = create_model(args, device)
    meanflow_head = MeanFlowHead(
        model.head,
        **checkpoint.get("meanflow_head_config", {}),
    ).to(device)
    used_ema = load_checkpoint(args, checkpoint, model, meanflow_head)
    model.eval()
    meanflow_head.eval()
    requires_grad(model, False)
    requires_grad(meanflow_head, False)

    out_dir = args.preview_dir
    if not out_dir:
        ckpt_stem = safe_path_part(Path(args.imf_ckpt).stem)
        weight_name = "ema" if used_ema else "online"
        out_dir = os.path.join(
            Path(args.imf_ckpt).parent,
            "vhead_previews",
            f"{ckpt_stem}-steps-{args.num_v_steps}-{weight_name}",
        )
        if args.normalize_each_step:
            out_dir += "-step-norm"
    os.makedirs(out_dir, exist_ok=True)

    preview_batch_size = args.preview_batch_size
    if preview_batch_size < 0:
        preview_batch_size = args.preview_num

    ptdtype = None if args.mixed_precision == "none" else torch.bfloat16
    saved_images = []
    image_idx = 0
    remaining = args.preview_num
    while remaining > 0:
        current_batch = min(preview_batch_size, remaining)
        class_id = torch.randint(0, args.num_classes, (current_batch,), device=device)
        with autocast_context(ptdtype):
            latents = generate_latents_autoregressive_v_head(
                model,
                meanflow_head,
                class_id,
                num_steps=args.num_v_steps,
                cfg_scale=args.preview_cfg,
                normalize_each_step=args.normalize_each_step,
            )
            samples = model.vae.decode(latents)

        samples = (
            torch.clamp(127.5 * samples + 128.0, 0, 255)
            .permute(0, 2, 3, 1)
            .to("cpu", dtype=torch.uint8)
            .numpy()
        )
        for sample in samples:
            Image.fromarray(sample).save(os.path.join(out_dir, f"{image_idx:03d}.png"))
            saved_images.append(sample)
            image_idx += 1
        remaining -= current_batch

    save_image_grid(saved_images, os.path.join(out_dir, "grid.png"))
    print(
        f"Saved {len(saved_images)} v-head preview samples to {out_dir} "
        f"(steps={args.num_v_steps}, cfg={args.preview_cfg}, "
        f"weights={'EMA' if used_ema else 'online'}, "
        f"step_normalize={args.normalize_each_step})"
    )


if __name__ == "__main__":
    parser = get_model_args()
    parser.add_argument("--imf-ckpt", type=str, required=True)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument(
        "--compile-model",
        action="store_true",
        help="Keep SphereAR torch.compile decorators active during v-head preview.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--preview-dir", type=str, default="")
    parser.add_argument("--preview-num", type=int, default=16)
    parser.add_argument("--preview-batch-size", type=int, default=8)
    parser.add_argument("--preview-seed", type=int, default=1234)
    parser.add_argument("--preview-cfg", type=float, default=1.0)
    parser.add_argument("--num-v-steps", type=int, default=100)
    parser.add_argument(
        "--mixed-precision", type=str, default="bf16", choices=["none", "bf16"]
    )
    parser.add_argument(
        "--step-normalize",
        dest="normalize_each_step",
        action="store_true",
        help="Project latents back to the sphere after each v-head Euler step.",
    )
    parser.set_defaults(normalize_each_step=False)
    main(parser.parse_args())
