# Paired Baked-CFG Distillation

This directory implements Experiments A and B from
`distill_dmd2/docs/baked_cfg_distillation_plan.md`.

The frozen oracle must be a `cond_uncond_separate` DMD2 checkpoint. For each
real prefix and shared noise sample it computes

```text
z_c = Normalize(G_oracle(noise, h_cond))
z_u = Normalize(G_oracle(noise, h_null))
target = Normalize(z_u + local_cfg * (z_c - z_u))
```

The baked student is initialized from the oracle head and is trained only with
paired spherical endpoint loss. There is no fake-score, DMD, or GAN loss.

- Experiment A uses `h_cond` plus an explicit local-CFG embedding. Deployment
  uses one AR branch, one KV cache, and one large head call per position.
- Experiment B fuses `h_cond`, `h_null - h_cond`, and local CFG before one large
  head call. Deployment retains two AR branches/two KV caches but reduces the
  two oracle head evaluations to one.

The scale residual and condition fuser are zero-initialized, so both students
start from the oracle conditional mapping.

## Training

Use `torchrun`, including for one GPU. The architecture and default teacher
checkpoint are read from the oracle metadata.

```bash
torchrun --standalone --nproc_per_node=4 distill_baked_cfg/train.py \
  --experiment a \
  --oracle-ckpt /exploration/jiayi/fastar/dmd2-base-real-no_gan-separate/epoch_5.pt \
  --data-path /dev/shm/ILSVRC2012_img_train.tar \
  --results-dir /exploration/jiayi/fastar/baked-cfg-a \
  --cfg-scale 4.6 \
  --cfg-schedule linear \
  --global-batch-size 512 \
  --token-sample-size -1
```

For Experiment B, change `--experiment a` to `--experiment b` and use a
different results directory.

To log real-prefix validation cosine by raster position, provide a validation
ImageFolder or tar file with `--validation-data-path`. Validation defaults to 8
images per GPU so it does not inherit a potentially large training microbatch.

Checkpoints contain the oracle path/SHA256, oracle step/epoch, baked CFG scale,
schedule, shared-noise flag, and normalization order. `--resume` rejects
incompatible oracle or CFG metadata.

## Sampling

Sampling uses the CFG scale and schedule baked into the checkpoint; they cannot
be overridden accidentally.

```bash
torchrun --standalone --nproc_per_node=4 distill_baked_cfg/sample_ddp.py \
  --baked-ckpt /exploration/jiayi/fastar/baked-cfg-a/last.pt \
  --per-proc-batch-size 32 \
  --num-fid-samples 50000 \
  --to-npz
```

EMA baked-student weights are used by default. Add `--no-ema` to sample the
online weights. `torch.compile` is disabled by default for both training and
sampling; add `--compile-model` for a controlled compile ablation.

## Single-AR Stage 0: AR Feature Diagnostics

Before training the null residual probe, quantify the conditional/null AR
representation gap using the frozen Experiment-B checkpoint. The diagnostic
reports per-position norms, norm ratios, cosine similarity, the Experiment-B
fuser correction, and the PCA spectrum of `h_null - h_cond`.

```bash
torchrun --standalone --nproc_per_node=4 \
  distill_baked_cfg/analyze_ar_features.py \
  --baked-ckpt /exploration/jiayi/fastar/baked-cfg-b/epoch_70.pt \
  --data-path /dev/shm/ILSVRC2012_img_train.tar \
  --output-dir /exploration/jiayi/fastar/single-ar-diagnostics \
  --max-samples 4096 \
  --per-proc-batch-size 8
```

The command writes both a tensor checkpoint and a human-readable JSON report.
It verifies the baked checkpoint's oracle SHA256 by default and uses center
cropping without training augmentation.

## Single-AR Stage 1: Frozen-AR Null Residual Probe

Stage 1 freezes the teacher AR, the successful Experiment-B fuser/head, and the
two-endpoint oracle. It trains only a small position-aware residual MLP:

```text
h_null_hat = h_cond + R_null(h_cond, absolute_position)
```

The initial objective combines final guided-token cosine loss, fused-feature
loss, and null-feature loss. Training uses real prefixes and absolute sampled
raster positions.

```bash
torchrun --standalone --nproc_per_node=4 \
  distill_baked_cfg/train_null_probe.py \
  --baked-ckpt /exploration/jiayi/fastar/baked-cfg-b/epoch_70.pt \
  --data-path /path/to/ILSVRC2012_img_train.tar \
  --validation-data-path /path/to/imagenet-val \
  --results-dir /exploration/jiayi/fastar/single-ar-null-probe \
  --global-batch-size 256 \
  --token-sample-size 64
```

Autoregressive sampling uses one conditional AR stream, one KV cache, the null
probe, the frozen Experiment-B fuser, and one large head call per position:

```bash
torchrun --standalone --nproc_per_node=4 \
  distill_baked_cfg/sample_null_probe.py \
  --probe-ckpt /exploration/jiayi/fastar/single-ar-null-probe/last.pt \
  --num-fid-samples 50000 \
  --to-npz
```

## Single-AR Stage 2: Adapted AR with Dual Readouts

Stage 2 keeps the SphereAR teacher weights frozen but makes the single AR path
trainable through one zero-initialized bottleneck adapter after every
Transformer block. It also trains a zero-initialized null-aware class-prompt
fuser and two position-aware residual readouts:

```text
class/null embeddings -> null-aware prompt -> one frozen AR + adapters -> q
q -> conditional readout --\
                           Experiment-B fuser -> frozen B head -> guided token
q -> null readout --------/
```

The Experiment-B fuser/head and the two-branch endpoint oracle remain frozen.
The real-prefix objective is `L_token + L_fused + 0.1 L_cond + 0.1 L_uncond` by
default. No GAN or DMD loss is used in this stage.

```bash
torchrun --standalone --nproc_per_node=4 \
  distill_baked_cfg/train_single_ar_stage2.py \
  --baked-ckpt /exploration/jiayi/fastar/baked-cfg-b/epoch_70.pt \
  --data-path /path/to/ILSVRC2012_img_train.tar \
  --validation-data-path /path/to/imagenet-val \
  --results-dir /exploration/jiayi/fastar/single-ar-stage2 \
  --global-batch-size 128 \
  --token-sample-size 64
```

Stage-2 checkpoints contain only the trainable increments plus EMA/optimizer
state. They bind the frozen teacher, Experiment-B checkpoint, and endpoint
oracle by path and SHA256. FID sampling deploys one AR/KV stream and one large
head call per raster position:

```bash
torchrun --standalone --nproc_per_node=4 \
  distill_baked_cfg/sample_single_ar_stage2.py \
  --stage2-ckpt /exploration/jiayi/fastar/single-ar-stage2/last.pt \
  --num-fid-samples 50000 \
  --to-npz
```
