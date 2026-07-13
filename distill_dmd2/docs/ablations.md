# DMD2 Distillation Ablations

This file lists the ablations currently exposed by `distill_dmd2/train.py` and
`distill_dmd2/sample_ddp.py`.

## Gradient Accumulation

Training supports gradient accumulation with:

```bash
--grad-accum-steps 1
--grad-accum-steps 2
--grad-accum-steps 4
```

`--global-batch-size` is the effective batch processed by one optimizer step
across all ranks:

```text
per_gpu_microbatch = global_batch_size / (world_size * grad_accum_steps)
```

Each optimizer step runs `grad_accum_steps` full microbatch passes through real
VAE encoding, AR conditioning, student generation, fake-score update, and
discriminator update. Losses are divided by `grad_accum_steps` before backward.
The dataloader drops incomplete effective batches at the end of an epoch.

## Current Default Baseline

The default distillation baseline is:

```bash
--token-sample-size 256
--cfg-scale 4.6
--cfg-schedule linear
--cfg-mode symmetric
--gan-domain latent_grid
--disc-type resnet
--gan-loss non-saturating
--dfake-gen-update-ratio 5
--dm-weight 1.0
--gan-weight 3e-3
```

The README command uses all 256 raster positions for 256x256, `patch_size=16`.
`-1` is equivalent to all raster positions.

## Training Ablations

### Teacher Checkpoint

Flags:

```bash
--teacher-ckpt /path/to/SphereAR_B.pt
--teacher-no-ema
```

Behavior:

- By default, the loader uses `checkpoint["ema"]` when present.
- `--teacher-no-ema` uses `checkpoint["model"]` when both exist.

Suggested comparisons:

```bash
# EMA teacher
--teacher-ckpt $TEACHER_CKPT

# Raw model teacher
--teacher-ckpt $TEACHER_CKPT --teacher-no-ema
```

### Model Scale

Inherited model flags:

```bash
--model SphereAR-B
--model SphereAR-L
--model SphereAR-H
--image-size 256
--image-size 512
--patch-size 16
--latent-dim 16
--num-classes 1000
--cls-token-num 16
```

Use the model flag that matches the teacher checkpoint.

### Real Prefix Construction

The training path is real-prefix only. Each batch is encoded by the frozen VAE,
and the frozen AR trunk builds per-token conditions from the real latent
prefixes. Student generation, distribution matching, fake-score training, and
the fake discriminator branch all use those real-prefix AR conditions.

Behavior:

- The AR condition prefix is always the clean VAE latent prefix from the current
  real batch.
- The frozen teacher AR trunk builds all training conditions from that real
  prefix path.

### Distillation CFG

Flags:

```bash
--cfg-scale 1.0
--cfg-scale 4.6
--cfg-schedule linear
--cfg-schedule constant
--cfg-mode symmetric
--cfg-mode teacher_only
```

`--cfg-scale`/`--cfg-schedule` set the guidance strength; `--cfg-mode` chooses
where it is applied inside the DMD loss and at sampling:

- `symmetric` (default): guides the frozen teacher score, the one-step student
  prediction, the fake score head and its training loss, and student sampling.
- `teacher_only`: guides the frozen teacher diffusion head alone; the student
  and fake score run unguided, matching DMD2-main placement semantics.

When `--cfg-scale 1.0`, the two modes are identical because there is no guidance
to place.

Suggested comparisons:

```bash
# Main baseline
--cfg-scale 4.6 --cfg-schedule linear --cfg-mode symmetric

# DMD2-main placement ablation
--cfg-scale 4.6 --cfg-schedule linear --cfg-mode teacher_only

# Unguided diagnostic
--cfg-scale 1.0

# Constant-schedule ablation
--cfg-scale 4.6 --cfg-schedule constant --cfg-mode symmetric
```

### Raster Position Sampling

Flags:

```bash
--token-sample-size -1
--token-sample-size 64
--token-sample-size 128
--token-sample-size 256
```

Behavior:

- `<= 0` or `>= seq_len`: use all raster positions.
- Positive values below `seq_len`: randomly sample that many positions per step.
- The sampled positions affect distribution matching and fake-score losses.
- For `--gan-domain latent_token`, the sampled positions also define the real
  and fake tokens seen by the token discriminator.
- For `--gan-domain image` and `--gan-domain latent_grid`, the GAN branch uses
  the full generated latent grid.

Suggested comparisons for 256x256, `patch_size=16`, `seq_len=256`:

```bash
--token-sample-size 32
--token-sample-size 64
--token-sample-size 128
--token-sample-size -1
```

### Loss Weights

Flags:

```bash
--dm-weight 1.0
--gan-weight 3e-3
```

Suggested comparisons:

```bash
--dm-weight 1.0 --gan-weight 1e-3
--dm-weight 1.0 --gan-weight 3e-3
--dm-weight 1.0 --gan-weight 1e-2
```

### DMD2 Update Ratio

Flag:

```bash
--dfake-gen-update-ratio 5
```

Behavior:

- fake score head updates every step
- discriminator updates every step
- student generator updates every `dfake_gen_update_ratio` steps
- on fake-score/discriminator-only steps, teacher CFG is not constructed for
  the DMD teacher score path

Suggested comparisons:

```bash
--dfake-gen-update-ratio 1
--dfake-gen-update-ratio 5
--dfake-gen-update-ratio 10
```

### GAN Domain and Discriminator

Flags:

```bash
--gan-domain image
--gan-domain latent_grid
--gan-domain latent_token
--gan-domain none
--disc-type resnet
--disc-type patchgan
--disc-type stylegan
--disc-dim 64
--gan-loss hinge
--gan-loss non-saturating
--diffusion-gan
```

GAN domains:

- `image`: fake samples are decoded by the frozen VAE and discriminated against
  real images.
- `latent_grid` (default): fake full latent grids are discriminated against
  VAE-encoded real latent grids.
- `latent_token`: sampled fake latent tokens are discriminated against sampled
  VAE-encoded real tokens with class and raster-position conditioning.
- `none`: disables GAN loss and discriminator updates.

Discriminator choices for the non-default `--gan-domain image`:

- `resnet`: class-conditional spectral-norm projection ResNet discriminator.
- `patchgan`: PatchGAN discriminator from the original SphereAR GAN utilities.
- `stylegan`: StyleGAN-like discriminator from the original SphereAR GAN
  utilities.

`latent_grid` and `latent_token` use their own projection discriminators and
ignore `--disc-type`.

`--diffusion-gan` is only supported for `latent_grid` and `latent_token`. It
adds SphereAR flow corruption before discriminator evaluation:
`noisy = t * latent + (1 - t) * noise`, with continuous flow time
`t = sigmoid(N(0, 1))`. The latent projection discriminator is conditioned on
the sampled `t`, mirroring DMD2-main's timestep-conditioned diffusion-GAN
classifier while using SphereAR's own flow noising distribution.

Suggested comparisons:

```bash
# Default baseline
--gan-domain latent_grid --gan-loss non-saturating
--gan-domain latent_grid --diffusion-gan --gan-loss non-saturating
--gan-domain latent_token --token-sample-size 64 --gan-loss non-saturating
--gan-domain latent_token --token-sample-size 64 --diffusion-gan --gan-loss non-saturating
--gan-domain image --disc-type resnet --gan-loss non-saturating
--gan-domain none --gan-weight 0
--disc-type resnet --gan-loss non-saturating
--disc-type resnet --gan-loss hinge
--disc-type resnet --disc-dim 32
--disc-type resnet --disc-dim 64
--disc-type resnet --disc-dim 128
```

### Optimizers

Flags:

```bash
--student-lr 2e-6
--fake-score-lr 2e-6
--disc-lr 2e-6
--weight-decay 0.01
--max-grad-norm 10.0
```

Suggested comparisons:

```bash
--student-lr 1e-6 --fake-score-lr 1e-6 --disc-lr 1e-6
--student-lr 2e-6 --fake-score-lr 2e-6 --disc-lr 2e-6
--student-lr 5e-6 --fake-score-lr 5e-6 --disc-lr 2e-6
--max-grad-norm 1.0
--max-grad-norm 10.0
```

### Precision

Flag:

```bash
--mixed-precision bf16
--mixed-precision none
```

Suggested comparisons:

```bash
--mixed-precision bf16
--mixed-precision none
```

### Torch Compile

Flag:

```bash
--compile-model
```

Behavior:

- Distillation training disables the SphereAR `torch.compile` decorators by
  default.
- `--compile-model` keeps those decorators active as an experimental ablation.
- This ablation currently has known bugs in the distillation training path, so
  the recommended commands leave it off.

### Batch, Schedule, Logging, Checkpointing

Flags:

```bash
--global-batch-size 64
--grad-accum-steps 1
--epochs 100
--max-steps -1
--global-seed 0
--num-workers 8
--log-every 50
--ckpt-every 1000
--keep-freq 10
--resume /path/to/last.pt
--preview-every -1
--preview-num 16
--preview-batch-size 0
--preview-dir ""
--preview-seed 1234
--tensorboard
--tensorboard-dir /path/to/tensorboard
--init-from ""
```

Suggested comparisons:

```bash
--global-batch-size 64
--global-batch-size 128
--global-batch-size 256 --grad-accum-steps 2
--global-batch-size 512 --grad-accum-steps 1
--max-steps 50000
--max-steps 200000
```

Save behavior:

- Rank 0 writes `$results_dir/last.pt` every `--ckpt-every` optimizer steps.
- Rank 0 also writes `$results_dir/last.pt` at the end of each epoch.
- If `--keep-freq > 0`, completed epochs divisible by `keep_freq` also write
  `$results_dir/epoch_{epoch}.pt`.
- Checkpoints contain the student head, fake score head, optional discriminator,
  all optimizer states, `epoch`, `step`, and CLI args.
- `step` is an optimizer step after gradient accumulation, not a microbatch.

Preview behavior:

- `--preview-every <= 0` disables training-time preview sampling.
- If enabled, rank 0 samples `--preview-num` images every `preview_every`
  optimizer steps.
- Images are written to `$results_dir/previews/step_{step}/` by default, with
  individual PNG files and a `grid.png`.
- `--preview-batch-size <= 0` samples all preview images in one batch.
- Preview sampling does not create `.npz` files and does not run FID/IS.
- Other ranks wait at a barrier while rank 0 writes preview images.

TensorBoard behavior:

- Required for training. If `torch.utils.tensorboard` is unavailable, the
  training script fails at startup.
- Rank 0 writes logs to `$results_dir/tensorboard` unless `--tensorboard-dir`
  is set.
- Scalar logging follows `--log-every` and records `loss/*`, `dmd/*`, `gan/*`,
  `grad/*`, `train/steps_per_sec`, `train/lr_*`, and `train/gpu_mem_gb`.
- Preview grids are also written to `images/fixed_samples` when
  `--preview-every > 0`.

Resume and initialization behavior:

- `--resume /path/to/last.pt` fully resumes the same training run.
- Full resume restores model weights, optimizer states, `epoch`, and `step`.
- `--init-from /path/to/last.pt` loads distillation model weights only and starts
  a fresh run from epoch 0 and step 0.
- `--resume` and `--init-from` are mutually exclusive.
- When resuming inside an epoch, the dataloader skips the already consumed
  microbatches implied by `step`, `epoch`, and `grad_accum_steps`.

Logging behavior:

- Logging happens every `--log-every` optimizer steps.
- Metrics are accumulated locally, then reduced across ranks by sum and count.
- Each metric is averaged by its own count. Generator-only metrics are therefore
  averaged only over generator update steps, not over fake-score-only steps.
- `steps/s` counts optimizer steps per second, not microbatches per second.

## Sampling Ablations

`distill_dmd2/sample_ddp.py` always samples with the autoregressive student path.

### Sampling CFG

Flags:

```bash
--cfg-mode symmetric
--cfg-scale 4.6
--cfg-schedule linear
```

`distill_dmd2/sample_ddp.py` resolves the CFG regime from the checkpoint's
training args by default, so the student is sampled the same way it was trained;
the flags above override that per run. Under `--cfg-mode symmetric`, the
autoregressive student applies sample-space CFG with conditional and null
classes fed through the AR trunk and guidance combined on the student
prediction. Under `--cfg-mode teacher_only`, or whenever `--cfg-scale 1.0`,
sampling uses the conditional class path only.

### Sampling Throughput

Flags:

```bash
--per-proc-batch-size 32
--num-fid-samples 50000
--mixed-precision bf16
--mixed-precision none
```

Suggested comparisons:

```bash
--per-proc-batch-size 16
--per-proc-batch-size 32
--per-proc-batch-size 64
```

### Sampling Seeds and Output

Flags:

```bash
--seed 99
--sample-dir samples
--sample-name ""
--to-npz
--keep-pngs
```

Suggested comparisons:

```bash
--seed 0
--seed 99
--seed 123
```

### Checkpoints for Sampling

Flags:

```bash
--teacher-ckpt /path/to/SphereAR_B.pt
--teacher-no-ema
--distill-ckpt /path/to/last.pt
```

The teacher checkpoint provides the frozen AR trunk and VAE. The distilled
checkpoint provides the one-step student head.

## Recommended Minimal Sweep

Start from:

```bash
--token-sample-size 256
--cfg-scale 4.6
--cfg-schedule linear
--cfg-mode symmetric
--disc-type resnet
--gan-domain latent_grid
--gan-weight 3e-3
--dfake-gen-update-ratio 5
```

Then sweep one axis at a time:

```bash
# Token positions
--token-sample-size 32
--token-sample-size 64
--token-sample-size 128
--token-sample-size -1

# CFG
--cfg-scale 1.0
--cfg-scale 4.6 --cfg-schedule linear --cfg-mode symmetric
--cfg-scale 4.6 --cfg-schedule linear --cfg-mode teacher_only
--cfg-scale 4.6 --cfg-schedule constant --cfg-mode symmetric

# GAN strength
--gan-domain image --gan-weight 3e-3
--gan-domain latent_grid --gan-weight 3e-3
--gan-domain latent_grid --diffusion-gan --gan-weight 3e-3
--gan-domain latent_token --token-sample-size 64 --gan-weight 3e-3
--gan-domain latent_token --token-sample-size 64 --diffusion-gan --gan-weight 3e-3
--gan-weight 1e-3
--gan-weight 3e-3
--gan-weight 1e-2

# Compile ablation
--compile-model
```
