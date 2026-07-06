# SphereAR Improved MeanFlow

This folder implements improved MeanFlow training for SphereAR latent tokens.
The AR backbone and MeanFlow head are trained from scratch; the SphereAR VAE is
loaded from a pretrained checkpoint and kept frozen.

## Algorithm

For a real image batch, the frozen VAE samples clean latent tokens `x0`. The AR
backbone reads the clean raster prefix and produces one condition per latent
position. The MeanFlow head predicts average velocity `u` and auxiliary
instantaneous velocity `v`.

For each image, sample `t >= r` from the logit-normal iMF time distribution. A
fraction `data_proportion` is set to `r = t`, giving ordinary flow-matching
samples. Then

```text
z_t = (1 - t) x0 + t eps
v_t = eps - x0
```

The first simple setting fixes the distilled CFG target with training
hyperparameters `cfg_omega`, `cfg_t_min`, and `cfg_t_max`. These values are not
model inputs; they only define the guided teacher velocity used as the training
target. When `cfg_omega > 1`, the EMA MeanFlow head computes the conditional and
unconditional velocities `v_c`, `v_u` for target construction and JVP tangent,
providing a stable target despite online model updates. When `cfg_omega = 1`,
CFG is disabled and the computation is skipped entirely — `v_g = v_t` and the
JVP tangent uses the ground-truth velocity directly. The loss is

```text
V = u_theta(z_t, h)
    + h stopgrad(d/dt u_theta(z_t, h))
h = t - r

loss = adaptive_mse(V, stopgrad(v_g))
     + adaptive_mse(v_theta(z_t, h), stopgrad(v_g))
```

Sampling starts from Gaussian latent noise at each AR position and applies

```text
z_r = z_t - (t - r) u_theta(z_t, t - r)
```

For one-step sampling, `t=1` and `r=0`.

## Preparation

Set paths:

```bash
export DATA_PATH=/path/to/ILSVRC2012_img_train.tar
export DATA_INDEX_PATH=/writable/path/ILSVRC2012_img_train.tar.index
export VAE_CKPT=/path/to/spherear_vae_or_full_spherear_ckpt.pt
export RESULT_DIR=/path/to/imf_spherear_b
```

## Train

```bash
torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  distill_imf/train.py \
  --data-path $DATA_PATH \
  --data-index-path $DATA_INDEX_PATH \
  --vae-ckpt $VAE_CKPT \
  --results-dir $RESULT_DIR \
  --model SphereAR-B \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --global-batch-size 512 \
  --grad-accum-steps 4 \
  --meanflow-lr 1e-3 \
  --ar-lr 2e-4 \
  --ar-update-ratio 4 \
  --warmup-epochs 10 \
  --weight-decay 0.0 \
  --beta2 0.95 \
  --ema 0.9999 \
  --token-sample-size 256 \
  --time-logit-mean -0.4 \
  --time-logit-std 1.0 \
  --data-proportion 0.5 \
  --cfg-omega 1.0 \
  --class-dropout-prob 0.1 \
  --norm-p 1.0 \
  --norm-eps 0.01 \
  --mixed-precision bf16 \
  --log-every 100 \
  --ckpt-every 1000 \
  --preview-every 1000 \
  --preview-num 16 \
  --preview-batch-size 8 \
  --preview-steps 4 \
  --preview-cfg 4.6
```

The defaults follow the iMF JAX config: logit-normal time distribution
`P_mean=-0.4`, `P_std=1.0`, `data_proportion=0.5`,
`class_dropout_prob=0.1`, adaptive weighting `norm_p=1.0`, `norm_eps=0.01`,
AdamW `meanflow_lr=1e-3`, `ar_lr=2e-4`, AR update ratio `4`,
`weight_decay=0`, `beta2=0.95`, EMA `0.9999`. Training uses pure flow matching
(`cfg_omega=1.0`) without CFG distillation; classifier-free guidance is applied
at inference time via `--preview-cfg` / `--cfg-scale`.

### EMA models

There are two independent EMA knobs, kept separate on purpose:

- `--ema` — **deployment EMA** decay. The averaged full model used for
  sampling, preview, and the exported checkpoint. This is the model you deploy.
- `--teacher-ema` — **target-teacher EMA** decay. A separate averaged model used
  *only* to produce the CFG target velocities (`v_c`, `v_u`) during training when
  `--cfg-omega > 1`. Default `-1.0` reuses the deployment EMA as the teacher (no
  extra copy); set `> 0` to maintain a dedicated teacher with its own decay.

By default the target head reads conditioning from the **online** AR backbone —
so the backbone keeps its gradient path (option 1). To instead draw the
target-side conditioning vector from the teacher EMA backbone (option 2), pass
`--teacher-ema-backbone`. This costs one extra backbone forward per step.

The teacher only enters the loss through the CFG target `v_c - v_u`, so
`--teacher-ema-backbone` requires `--cfg-omega > 1`. Without CFG the regression
target is `v_g = noise - x0` — the exact, model-free instantaneous velocity —
so a teacher has no slot in the loss (stabilizing the head's *input* conditioning
in that regime is TTUR's job, not the EMA teacher's). The teacher EMA is
**orthogonal to TTUR** and composes with any `--ar-update-ratio`: TTUR slows the
online backbone's update cadence, the teacher EMA stabilizes the target signal.
Never feed EMA-backbone conditioning to the *student* path — that would cut the
online backbone's only gradient source and freeze it.

Resume:

```bash
torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  distill_imf/train.py \
  --data-path $DATA_PATH \
  --data-index-path $DATA_INDEX_PATH \
  --vae-ckpt $VAE_CKPT \
  --results-dir $RESULT_DIR \
  --resume $RESULT_DIR/last.pt \
  --model SphereAR-B \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --global-batch-size 1024 \
  --grad-accum-steps 1 \
  --meanflow-lr 1e-3 \
  --ar-lr 2e-4 \
  --ar-update-ratio 4 \
  --warmup-epochs 10 \
  --weight-decay 0.0 \
  --beta2 0.95 \
  --ema 0.9999 \
  --token-sample-size 256 \
  --time-logit-mean -0.4 \
  --time-logit-std 1.0 \
  --data-proportion 0.5 \
  --cfg-omega 1.0 \
  --class-dropout-prob 0.1 \
  --norm-p 1.0 \
  --norm-eps 0.01 \
  --mixed-precision bf16 \
  --log-every 100 \
  --ckpt-every 1000 \
  --preview-every 1000 \
  --preview-num 16 \
  --preview-batch-size 8 \
  --preview-cfg 4.6
```

Training writes `last.pt`, rotates the previous checkpoint to `prev.pt`, keeps
`epoch_*.pt` every `--keep-freq` epochs, logs scalars to TensorBoard, and writes
preview samples when `--preview-every > 0`.

## Sample

```bash
torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  distill_imf/sample_ddp.py \
  --imf-ckpt $RESULT_DIR/last.pt \
  --model SphereAR-B \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --num-sampling-steps 1 \
  --cfg-scale 4.6 \
  --per-proc-batch-size 32 \
  --num-fid-samples 50000 \
  --to-npz
```

Sampling uses EMA weights by default. Add `--no-ema` to sample online weights.
Inference-time CFG (`--cfg-scale`) linearly extrapolates between conditional and
unconditional velocity predictions, then projects back to the sphere after each
ODE step. Set `--cfg-scale 1.0` to disable.
