import argparse
import csv
import time
from contextlib import nullcontext
from pathlib import Path

import torch


def parse_early_flags():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--no-compile", action="store_true")
    return parser.parse_known_args()[0]


if parse_early_flags().no_compile:
    torch.compile = (
        lambda fn=None, *args, **kwargs: fn if fn is not None else (lambda f: f)
    )

from SphereAR.model import create_model, get_model_args  # noqa: E402

CFG_SCALES = [1.0, 4.5]


def load_model(args, device):
    model = create_model(args, device)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "ema" in checkpoint and not args.no_ema:
        state_dict = checkpoint["ema"]
        weight_key = "ema"
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
        weight_key = "model"
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        weight_key = "state_dict"
    else:
        state_dict = checkpoint
        weight_key = "raw"

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"Loaded {weight_key} weights from {args.ckpt}")
    return model


def sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def run_images(model, labels, args, precision, record_every=0):
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=precision)
        if labels.device.type == "cuda" and precision is not None
        else nullcontext()
    )
    last_sample = None
    timeline = []
    start = time.perf_counter()
    with autocast_ctx:
        for i in range(labels.shape[0]):
            # batch size is exactly 1 here; SphereAR.sample decodes this single
            # latent grid with model.vae.decode(x) after the AR rollout.
            last_sample = model.sample(
                labels[i : i + 1],
                sample_steps=args.current_sample_steps,
                cfg_scale=args.current_cfg_scale,
                cfg_schedule=args.cfg_schedule,
            )
            images_done = i + 1
            if record_every > 0 and (
                images_done % record_every == 0 or images_done == labels.shape[0]
            ):
                sync_if_cuda(labels.device)
                timeline.append((images_done, time.perf_counter() - start))
    return last_sample, timeline


def save_timeline_csv(timelines, csv_path):
    if not csv_path:
        return
    path = Path(csv_path)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["diffusion_head_steps", "cfg_scale", "images_generated", "seconds"]
        )
        for (sample_steps, cfg_scale), timeline in timelines.items():
            for images_done, elapsed in timeline:
                writer.writerow(
                    [sample_steps, cfg_scale, images_done, f"{elapsed:.6f}"]
                )


def save_timeline_svg(timelines, svg_path, title):
    if not svg_path:
        return
    path = Path(svg_path)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)

    all_points = [point for timeline in timelines.values() for point in timeline]
    if not all_points:
        return
    max_images = max(images for images, _ in all_points)
    max_seconds = max(seconds for _, seconds in all_points)
    max_seconds = max(max_seconds, 1e-6)

    width, height = 900, 560
    left, right, top, bottom = 85, 35, 60, 75
    plot_w = width - left - right
    plot_h = height - top - bottom
    colors = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c"]

    def x_pos(images):
        return left + plot_w * images / max_images

    def y_pos(seconds):
        return top + plot_h * (1.0 - seconds / max_seconds)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-family="Arial" font-size="20" fill="#111827">{title}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#111827" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#111827" stroke-width="1.5"/>',
    ]

    for i in range(6):
        frac = i / 5
        x = left + plot_w * frac
        images = int(round(max_images * frac))
        lines.extend(
            [
                f'<line x1="{x:.1f}" y1="{top + plot_h}" x2="{x:.1f}" y2="{top + plot_h + 6}" stroke="#111827"/>',
                f'<text x="{x:.1f}" y="{top + plot_h + 26}" text-anchor="middle" font-family="Arial" font-size="12" fill="#374151">{images}</text>',
            ]
        )

    for i in range(6):
        frac = i / 5
        y = top + plot_h * (1.0 - frac)
        seconds = max_seconds * frac
        lines.extend(
            [
                f'<line x1="{left - 6}" y1="{y:.1f}" x2="{left}" y2="{y:.1f}" stroke="#111827"/>',
                f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e5e7eb"/>',
                f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#374151">{seconds:.1f}</text>',
            ]
        )

    for idx, ((sample_steps, cfg_scale), timeline) in enumerate(timelines.items()):
        color = colors[idx % len(colors)]
        points = " ".join(
            f"{x_pos(images):.1f},{y_pos(seconds):.1f}"
            for images, seconds in timeline
        )
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{points}"/>'
        )
        for images, seconds in timeline:
            lines.append(
                f'<circle cx="{x_pos(images):.1f}" cy="{y_pos(seconds):.1f}" r="3.5" fill="{color}"/>'
            )
        legend_y = top + 24 * idx
        legend_x = left + plot_w - 160
        lines.extend(
            [
                f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 28}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>',
                f'<text x="{legend_x + 36}" y="{legend_y + 4}" font-family="Arial" font-size="13" fill="#111827">steps={sample_steps}, cfg={cfg_scale}</text>',
            ]
        )

    lines.extend(
        [
            f'<text x="{left + plot_w / 2}" y="{height - 25}" text-anchor="middle" font-family="Arial" font-size="14" fill="#111827">images generated</text>',
            f'<text x="22" y="{top + plot_h / 2}" text-anchor="middle" font-family="Arial" font-size="14" fill="#111827" transform="rotate(-90 22 {top + plot_h / 2})">seconds</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(lines))


def benchmark_steps(model, labels, args, sample_steps, cfg_scale, precision):
    args.current_sample_steps = sample_steps
    args.current_cfg_scale = cfg_scale

    warmup_labels = labels[: args.warmup_images]
    if warmup_labels.numel() > 0:
        run_images(model, warmup_labels, args, precision)
        sync_if_cuda(labels.device)

    if labels.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(labels.device)
        sync_if_cuda(labels.device)
    start = time.perf_counter()
    _, timeline = run_images(
        model,
        labels,
        args,
        precision,
        record_every=args.record_every_images,
    )
    sync_if_cuda(labels.device)
    elapsed = time.perf_counter() - start

    peak_mem_gb = None
    if labels.device.type == "cuda":
        peak_mem_gb = torch.cuda.max_memory_allocated(labels.device) / 1024**3
    return elapsed, peak_mem_gb, timeline


def main(args):
    if args.device.startswith("cuda"):
        assert torch.cuda.is_available(), "CUDA is required for --device cuda"
    device = torch.device(args.device)
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    precision = {"none": None, "bf16": torch.bfloat16}[args.mixed_precision]
    model = load_model(args, device)

    if args.class_id >= 0:
        labels = torch.full(
            (args.num_images,),
            args.class_id,
            device=device,
            dtype=torch.long,
        )
    else:
        labels = torch.randint(
            0,
            args.num_classes,
            (args.num_images,),
            device=device,
            dtype=torch.long,
        )

    print(
        "Benchmark config: "
        f"num_images={args.num_images}, batch_size=1, "
        f"decode_batch_size=1, cfg_scales={CFG_SCALES}, "
        f"cfg_schedule={args.cfg_schedule}, precision={args.mixed_precision}"
    )
    print(
        "Note: cfg_scale=1.0 runs without cond/null CFG; cfg_scale=4.5 uses "
        "cond/null CFG inside the diffusion head. The output image batch and "
        "final VAE decode batch remain 1."
    )

    timelines = {}
    for sample_steps in args.sample_steps:
        for cfg_scale in CFG_SCALES:
            elapsed, peak_mem_gb, timeline = benchmark_steps(
                model, labels, args, sample_steps, cfg_scale, precision
            )
            timelines[(sample_steps, cfg_scale)] = timeline
            img_per_sec = args.num_images / elapsed
            sec_per_img = elapsed / args.num_images
            mem = "" if peak_mem_gb is None else f", peak_mem={peak_mem_gb:.2f} GiB"
            print(
                f"diffusion_head_steps={sample_steps}, cfg_scale={cfg_scale}: "
                f"total={elapsed:.3f}s, sec/img={sec_per_img:.4f}, "
                f"img/s={img_per_sec:.3f}{mem}"
            )
            for images_done, checkpoint_elapsed in timeline:
                print(
                    f"  time-images_generated={checkpoint_elapsed:.3f}s-{images_done}"
                )

    save_timeline_csv(timelines, args.output_csv)
    save_timeline_svg(
        timelines,
        args.output_plot,
        title="SphereAR sampling time, batch size 1",
    )
    if args.output_csv:
        print(f"Saved timeline CSV to {args.output_csv}")
    if args.output_plot:
        print(f"Saved timeline plot to {args.output_plot}")


if __name__ == "__main__":
    parser = get_model_args()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--num-images", type=int, default=10000)
    parser.add_argument("--sample-steps", type=int, nargs="+", default=[100, 1])
    parser.add_argument(
        "--cfg-schedule", type=str, default="linear", choices=["linear", "constant"]
    )
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--class-id", type=int, default=-1)
    parser.add_argument("--warmup-images", type=int, default=2)
    parser.add_argument("--record-every-images", type=int, default=1000)
    parser.add_argument("--output-plot", type=str, default="benchmark_sampling_time.svg")
    parser.add_argument("--output-csv", type=str, default="benchmark_sampling_time.csv")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--mixed-precision", type=str, default="bf16", choices=["none", "bf16"]
    )
    main(parser.parse_args())
