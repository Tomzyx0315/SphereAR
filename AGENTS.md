# FastAR / SphereAR Project Memory

Use this file as persistent project context for future Codex sessions. Treat the
current worktree as authoritative: it may contain intentional, uncommitted
changes, deleted experimental directories, and local benchmark utilities. Do
not overwrite or revert unrelated user changes.

## Environment

- Repository root: `/exploration/jiayi/FastAR-code`
- Preferred Conda environment: `sar`
- Python: `/exploration/jiayi/miniconda3/envs/sar/bin/python`
- Verified stack: PyTorch 2.7.1+cu118, FlashAttention 2.8.3
- Hardware seen during validation: 4x NVIDIA RTX 4090 D, 24 GiB each
- Training and sampling require CUDA/NCCL. Invoke scripts with `torchrun`, even
  for a one-GPU distributed smoke test.
- Local checkpoints seen in the repository: `SphereAR_B.pt`, `SphereAR_L.pt`,
  and `vae.pt`. Do not modify them.

## Core Architecture

SphereAR is continuous-token raster autoregression, not discrete-token AR,
next-scale AR, or masked/set generation.

1. The S-VAE encodes an image into a square grid of Power-Spherical latent
   tokens. At 256x256 with patch size 16, the grid has 16x16=256 tokens; the
   default latent dimension is 16.
2. Every valid latent token is normalized to radius `sqrt(latent_dim)` (4 for
   latent_dim=16). This includes VAE samples and generated tokens after CFG.
3. A causal Transformer consumes class tokens followed by the known latent
   prefix. With 16 class tokens and 256 image tokens, teacher-forcing input
   length is 271: `[class tokens, z_0, ..., z_254]`. Its last 256 hidden states
   condition targets `[z_0, ..., z_255]`; this shift is correct.
4. The Transformer does not directly regress the next token. A conditional
   MLP flow/diffusion head generates each continuous token from Gaussian noise.
5. The head is trained with a linear conditional flow-matching objective:
   `t=sigmoid(N(0,1))`, `x_t=(1-t)*noise+t*target`, target velocity
   `target-noise`, and velocity MSE.
6. Original sampling remains strictly autoregressive across 256 raster
   positions. Per token, the current sampler runs `sample_steps`
   Euler-Maruyama updates plus one final Euler update. At the common 100-step
   setting this is 101 head calls per token, or 25,856 head calls per image.

Primary files:

- `SphereAR/model.py`: model construction, training shift, CFG and AR sampling
- `SphereAR/vae.py`, `SphereAR/psd.py`: hyperspherical VAE and posterior
- `SphereAR/diff_head.py`: flow-matching head
- `SphereAR/sampling.py`: Euler-Maruyama/Euler solver and CFG velocity combine
- `SphereAR/layers.py`: causal Transformer, 2D RoPE, FlashAttention, KV cache
- `train.py`: original VAE or AR training
- `sample_ddp.py`: original multi-step sampling

## Model Sizes and Verified Shapes

- SphereAR-B: AR dim 768, 24 layers/12 heads; head dim 768, 6 ResBlocks;
  approximately 279.9M total parameters, including 75.4M VAE, 182.4M AR, and
  22.1M diffusion head.
- SphereAR-L: AR dim 1024, 32 layers/16 heads; head dim 1024, 8 ResBlocks;
  approximately 551.8M total parameters.
- Official configurations use attention head dimension 64.
- Real SphereAR-B validation produced latent `[B,256,16]`, AR input
  `[B,271,768]`, conditions `[B,256,768]`, and token norms numerically equal to
  4.

Important original-training detail: the AR model freezes its VAE during
construction. Original `train.py` should normally receive `--trained-vae`;
otherwise it can silently train the AR model against a randomly initialized,
frozen VAE.

## Current DMD2 Pipeline

The current worktree implements DMD2-style one-step distillation under
`distill_dmd2/`.

- Teacher VAE, AR trunk, class conditioning, and original flow head are frozen.
- `OneStepHead` is initialized from the teacher head and predicts
  `noise + velocity(noise, t=0, condition)`, followed by spherical
  normalization.
- `FakeScoreHead` is initialized from the same teacher head and trained online
  on student-generated tokens.
- Distribution matching noises detached student tokens, obtains clean endpoint
  estimates from frozen teacher and fake score heads, and uses their normalized
  gap as a stop-gradient surrogate for the student.
- Optional GAN domains are decoded image, full latent grid, individual latent
  token, or none.
- Distillation training currently uses real VAE prefixes. Sampling feeds
  student tokens back autoregressively. This real-prefix versus student-prefix
  mismatch is the main remaining algorithmic/exposure-bias risk.
- DMD2 reduces each token from 101 head calls to one, but retains all 256 serial
  AR positions and the VAE decoder. It is compute distillation, not a one-step
  whole-image generator or parameter compression.

### `dmd2-cond-uncond` branch semantics

This branch intentionally replaces guided-in-loss DMD with separate
conditional/unconditional distillation:

- Training always constructs conditional and null AR conditions from the same
  real latent prefix, independent of the requested sampling CFG scale.
- The shared student head receives shared base noise and produces explicit
  branch latents `[2,B,N,D]`: branch 0 is conditional and branch 1 is null.
  Both branches are hyperspherically normalized separately.
- Teacher and fake-score endpoints are evaluated separately under their matching
  condition; there is no CFG combination in DM or fake-score training.
- DM and fake-score losses are the equal average of conditional and null branch
  losses. The class-conditional GAN uses only branch 0.
- Checkpoints store `distill_mode="cond_uncond_separate"`. Full resume requires
  that mode; weight-only `--init-from` may use older compatible head weights with
  a warning. Sampling rejects checkpoints without the matching mode.
- CFG is applied only during preview/sampling: generate individually normalized
  conditional/null endpoints from shared noise, compute
  `normalize(z_u + s_i * (z_c - z_u))`, then feed the same guided token to both
  AR caches. CFG=1 takes a conditional-only fast path.
- Important experimental limitation: matching the two marginal endpoint
  distributions does not guarantee that endpoint CFG equals the teacher's
  multi-step velocity CFG. The shared-noise coupling is learned only indirectly.

Important files:

- `distill_dmd2/distiller.py`: real-prefix conditions, one-step generation,
  CFG, DM and fake-score losses
- `distill_dmd2/heads.py`: student and fake-score heads
- `distill_dmd2/train.py`: DDP optimization/update schedule
- `distill_dmd2/sample_ddp.py`: distilled autoregressive sampling
- `distill_dmd2/gan.py`: image/latent discriminators and adversarial losses

## Training Vectorization Implemented in This Worktree

The real-prefix training path has been optimized because all raster conditions
are already known after one frozen AR forward:

- Student generation flattens independent `[position,batch]` tokens and runs
  the student head in large batches instead of 256 tiny forwards.
- Distribution matching batches selected positions so the teacher and fake
  score heads each run once per chunk instead of once per position.
- `fake_score_loss` was already batched; it now reuses the common condition
  layout helper.
- CFG conditions are interpreted as `[branch,batch,position,channel]`, flattened
  branch-major and position-major/batch-minor. Position-dependent CFG uses the
  absolute selected positions, preserving the existing `pos/seq_len` formula.
- `--head-token-batch-size` defaults to 16384 and limits flattened tokens per
  head forward. Values <=0 disable chunking. It controls individual forward
  size/workspace, not total student activations retained until backward.
- Autoregressive inference was intentionally not vectorized because position
  `i+1` depends on generated token `i`.

Measured SphereAR-B, BF16, B=2 component timings on RTX 4090 D after warmup:

- Student real-prefix path: about 0.42-0.45 s serial versus 0.0026-0.0044 s
  vectorized.
- DM over all 256 positions: about 0.71 s serial versus 0.0038-0.0044 s
  vectorized.

Validation covered CFG=1 and guided linear/constant CFG, non-contiguous position
subsampling, tail chunks, gradients, BF16, gradient checkpointing, and
single-/multi-rank DDP. Float64 toy references match to numerical precision;
real BF16 heads have small expected differences because large and small GEMMs
accumulate differently. Vectorized `randn(P,B,D)` also changes the fixed-seed
CUDA RNG trajectory relative to P calls of `randn(B,D)`; distributions remain
equivalent, but continuation is not bitwise identical.

## Known Issues / Risks

1. High priority: original SphereAR linear CFG has a first-token bug. The outer
   model creates conditional/null branches from global `cfg_scale>1`, but the
   position-0 scheduled scale is exactly 1. The low-level sampler uses the local
   scale to decide whether CFG is active, so it draws independent first tokens
   for the two branches. Constant CFG is unaffected, and the DMD2 CFG path keeps
   shared noise correctly. Fix by separating global branch activation from the
   local guidance value.
2. DMD2 real-prefix training versus student-prefix autoregressive sampling is
   off-policy. Image/full-grid GAN training also sees grids whose tokens were
   independently conditioned on real prefixes, not deployed student prefixes.
3. If using PatchGAN, the generator adversarial forward forces the discriminator
   to eval mode while discriminator training uses train mode. PatchGAN contains
   BatchNorm, so G and D see different discriminator functions. ResNet and the
   current StyleGAN discriminator do not have this BatchNorm issue.
4. CLI default `--gan-domain none` differs from some README/ablation prose that
   describes image GAN as the baseline. Check the explicit command, not prose.
5. Linear CFG uses `pos/seq_len`, so the final position is slightly below the
   requested maximum scale. This is existing behavior and may be intentional.
6. 2D RoPE implicitly requires attention head dimension divisible by 4; official
   models use 64, but the constructor only directly asserts divisibility by the
   number of heads.
7. KV cache uses parameter dtype (normally FP32), even under BF16 autocast, and
   can be a major sampling-memory cost.

## Performance Reference

SphereAR-B, batch 1, BF16, no compile, RTX 4090 D:

- DMD2 one-step latent autoregressive rollout: roughly 3.9 s
- Original 4 sampling steps: roughly 7.0 s
- Original 16 steps: roughly 10.3 s
- Original 32 steps: roughly 17.3 s
- Original 100 steps: roughly 44.1 s
- Warm VAE decode alone: roughly 0.01 s

These measurements show that 101x fewer head calls do not imply 101x end-to-end
speedup because the 256-step AR chain remains.

## Working Practices

- Use `rg`/`rg --files` for searches.
- Use `apply_patch` for edits.
- Run Python checks with the `sar` interpreter.
- Before changing algorithms, inspect `git status`; the worktree is intentionally
  dirty and contains user-owned changes.
- For relevant modifications, run at minimum `py_compile`, `git diff --check`,
  a small CUDA smoke test, and CFG/layout/gradient checks.
- Do not claim real distilled image quality without an actual distillation
  checkpoint. The local student timing tests used teacher-initialized heads when
  no distilled checkpoint was present.
