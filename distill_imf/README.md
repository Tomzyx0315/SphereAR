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

The distilled CFG target is fixed with training hyperparameters `cfg_omega`,
`cfg_t_min`, and `cfg_t_max`. These values are not model inputs; they only define
the guided teacher velocity used as the training target. When `cfg_omega > 1`,
the MeanFlow head computes the conditional and unconditional velocities `v_c`,
`v_u` (under stop-gradient) for target construction and JVP tangent. When
`cfg_omega = 1`, CFG is disabled and the computation is skipped entirely —
`v_g = v_t` and the JVP tangent uses the ground-truth velocity directly. The
loss is

```text
h = t - r

V = u_theta(z_t, t, h)
    + h stopgrad(d/dt u_theta(z_t, t, h))

loss = adaptive_mse(V, stopgrad(v_g))
     + adaptive_mse(v_theta(z_t, t), stopgrad(v_g))
```

The shared trunk and auxiliary `v` branch condition on `t` with a low-frequency
sinusoidal embedder (`time_factor=8` by default). The `u` branch additionally
receives an `h` embedder with the same default frequency scale. The JVP time
direction is linearly warmed up over the first `--tangent-warmup-steps` optimizer
steps, and AdaLN modulation vectors are RMS-capped by
`--imf-adaln-mod-rms-clip`.

Sampling starts from Gaussian latent noise at each AR position and applies

```text
z_r = z_t - (t - r) u_theta(z_t, t, t - r)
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
  --grad-accum-steps 1 \
  --meanflow-lr 3e-4 \
  --warmup-epochs 10 \
  --weight-decay 5e-2 \
  --beta2 0.95 \
  --max-grad-norm 1.0 \
  --ema 0.9999 \
  --token-sample-size 256 \
  --time-logit-mean -0.4 \
  --time-logit-std 1.0 \
  --imf-t-time-factor 8 \
  --imf-h-time-factor 8 \
  --imf-adaln-mod-rms-clip 1.0 \
  --tangent-warmup-steps 10000 \
  --data-proportion 0.5 \
  --cfg-omega 4.0 \
  --cfg-t-min 0.4 \
  --cfg-t-max 0.65 \
  --class-dropout-prob 0.1 \
  --norm-p 1.0 \
  --norm-eps 0.01 \
  --mixed-precision bf16 \
  --log-every 100 \
  --ckpt-every 1000 \
  --preview-every 1000 \
  --preview-num 16 \
  --preview-batch-size 8 \
  --preview-steps 1 \
  --preview-cfg 1.0
```

Resume:

```bash
# Use the same command as above and add:
--resume $RESULT_DIR/last.pt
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
  --per-proc-batch-size 32 \
  --num-fid-samples 50000 \
  --to-npz
```

Sampling uses the deployment EMA weights by default. Add `--no-ema` to sample
online weights. 

## Extensions beyond iMeanFlow

The first training command follows the plain iMeanFlow-style setup. The knobs
below are additions on top of that setup; they are all **off by default**, so
omitting them gives the plain iMF behavior. Enable them only to ablate.

### TTUR (two-timescale updates)

Train the AR backbone on a slower timescale than the MeanFlow head:

- `--ar-lr <lr>` — AR backbone learning rate. Defaults to `--meanflow-lr` (single
  LR, no TTUR). Set lower (e.g. `1e-5`) to slow the backbone.
- `--ar-update-ratio <N>` — step the backbone once every `N` optimizer steps
  (`1` = every step = iMF; `>1` = TTUR).

Rationale: the head is a learned "critic" that turns velocity error into the
backbone's conditioning gradient. Slowing the backbone lets the head stay a good
critic, so the backbone receives better-directed gradients. It is a coupled-system
dynamics choice, not steepest descent on a single loss.

### Target-teacher EMA

The CFG targets `v_c`/`v_u` come from the online head by default (iMF). Two knobs,
fully **decoupled** from the deployment `--ema` (which only affects sampling):

- `--teacher-ema <decay>` — the only switch affecting the targets, and only when
  `--cfg-omega > 1`. Default `-1.0` = no teacher (online targets, iMF). Set `> 0`
  to maintain a dedicated EMA teacher that supplies a more stable target.
- `--teacher-ema-backbone` — also draw the target-side conditioning vector from
  the teacher EMA backbone, not just the head (requires `--teacher-ema > 0`).
  Costs one extra backbone forward per step.

Notes: the teacher only enters through the CFG target `v_c - v_u`, so it does
nothing when `cfg_omega = 1` (there the target is the exact, model-free
`v_g = noise - x0`). It is orthogonal to TTUR and composes with any
`--ar-update-ratio`. Never feed EMA-backbone conditioning to the *student* path —
that would cut the online backbone's only gradient source and freeze it.

### Pure flow matching + inference-time CFG

Instead of distilling a fixed `omega` into the model, train a plain flow-matching
model and apply guidance only at sampling:

- Train with `--cfg-omega 1.0` (no distillation; the `cfg-t-min/max` knobs are
  ignored).
- Guide at inference with `--preview-cfg <s>` (preview) and `--cfg-scale <s>`
  (sampling), `s > 1`. This linearly extrapolates between the conditional and
  unconditional velocity predictions, then projects back to the sphere after each
  ODE step. Requires `--class-dropout-prob > 0` during training so the model
  learns an unconditional branch.

### Preview / sampling steps

- `--preview-steps <N>` — ODE steps for training-time preview images (default 1,
  matching iMF's single-step eval; higher gives cleaner previews).
- Multi-step sampling uses a uniform `linspace(1, 0, N+1)` schedule, same as iMF.

## Differences from iMeanFlow

This implementation keeps the iMeanFlow training objective, but adapts the
conditioning interface to SphereAR's latent-token MLP head.

The reference iMeanFlow DiT does not explicitly condition on `t`; it conditions
on `h = t - r` plus class / CFG tokens. Those scalar conditions are injected as
prefix tokens, and the transformer has enough depth and attention capacity to
read and mix them with image tokens. In that setting, a low-frequency scalar
embedding can still work because the token slot itself carries condition identity
and the transformer can repeatedly attend to it.

SphereAR's diffusion head is much smaller and uses AdaLN modulation instead of
prefix-token attention. For this reason, `distill_imf` makes the scalar
conditioning more explicit:

```text
v branch: y_v = SiLU(E_t(t) + E_c(c))
u branch: y_u = SiLU(E_t(t) + E_h(h) + E_c(c))
```

The auxiliary `v` head only receives `t` because it represents the instantaneous
velocity at the current noisy point. The `u` head receives both `t` and `h`,
because it represents the average velocity over the interval from `t` to `r`.

The timestep frequencies are also adjusted. SphereAR's original diffusion head
uses a `1000 * t` sinusoidal embedding, which gives strong timestep resolution in
ordinary flow matching but can make the iMF JVP term numerically sharper because
the derivative of the scalar embedding enters `d/dt u_theta`. Following the
stability argument from continuous consistency models, this repo uses lower
positional-style frequency scales by default:

```text
E_t: time_factor = 8
E_h: time_factor = 8
```

The values are controlled by `--imf-t-time-factor` and
`--imf-h-time-factor`. Keeping them equal avoids making the `h` derivative much
sharper than the `t` derivative in the JVP path.

Two extra continuous-time stabilization knobs are enabled by default:

- `--imf-adaln-mod-rms-clip 1.0` caps AdaLN scale / shift / gate modulation RMS.
  This is a conservative analogue of sCM's normalized adaptive modulation.
- `--tangent-warmup-steps 10000` linearly warms up the JVP time direction. At
  convergence this reaches 1, so the final iMF target remains
  `u + h stopgrad(d/dt u)`.

This implementation does not subtract `E_h(0)` from the `h` embedding and does
not clip or normalize the `h * d/dt u` target correction by default.
