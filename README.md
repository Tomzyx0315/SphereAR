# SphereAR DMD2 One-Step Distillation

This repository adds a DMD2-style one-step distillation pipeline for the SphereAR diffusion head.

## Algorithm

The distillation pipeline trains a one-step student head on top of a frozen SphereAR teacher. The teacher provides the VAE, autoregressive trunk, class conditioning path, and pretrained diffusion head. The default prefix mode is `real`: the current real batch is encoded by the frozen VAE, then the frozen AR trunk builds per-token conditions from the real-image latent prefixes. The student maps one noise vector plus the current AR condition to one hyperspherical latent token.

The student head is initialized from the teacher diffusion head. For each generated latent token, the one-step prediction is normalized with the same VAE latent normalization used by SphereAR sampling.

The training code also supports `teacher_forcing` prefixes, where the teacher first samples a clean latent token sequence with its multi-step diffusion head. `real` and `teacher_cache` prefixes can optionally add token-wise prefix noise before AR conditioning. Sampling for checking always uses the autoregressive student path.

`teacher_cache` prefixes use offline-cached teacher clean latent grids. The AR
conditions are still built online from those cached clean prefixes, but the
expensive teacher multi-step sampling is removed from the training loop.

Self-forcing is available as a second-stage training mode with `--self-forcing`. In this mode, the student rolls out latent tokens autoregressively and the AR prefix for position `i` is built from previously generated student tokens. The one-step head and AR backbone are optimized together; the VAE and teacher diffusion head stay frozen by default. Self-forcing detaches previous generated tokens and previous KV cache entries by default; use `--no-self-forcing-detach-cache` for the full-history-gradient ablation. Self-forcing checkpoints store the updated AR backbone, and sampling loads it automatically. As an experimental SphereAR-specific ablation, `--self-forcing-train-real-score` also updates the teacher diffusion head on real latents at the fake-score update frequency so the real score can track the moving AR-condition distribution; this is not part of the recommended command.

The generator objective is the weighted sum of:

- Distribution matching loss: generated latents are noised at a random timestep, then scored by the frozen teacher diffusion head and a trainable fake score head. Their predicted clean-latent gap defines the DMD gradient surrogate used to update the one-step student.
- GAN generator loss: generated samples are evaluated by a class-conditional discriminator. The default domain is the full latent grid (`--gan-domain latent_grid`); `--gan-domain image` (decoded images), `--gan-domain latent_token`, and `--gan-domain none` are available ablations. Latent GAN domains can enable DMD2-style diffusion-GAN input noising with `--diffusion-gan`.

The fake score head is also initialized from the teacher diffusion head and is trained online on generated latents. The discriminator is trained on real ImageNet images with their dataset labels and decoded student samples with their sampled class labels. The same generated batch is reused for the student update, fake score update, and discriminator fake branch.

Classifier-free guidance has two controls. `--teacher-sample-cfg-scale` controls the teacher samples used as clean prefixes in `teacher_forcing` mode and teacher-cache generation; it is unused by the default `real` prefix mode. `--cfg-scale` (with `--cfg-schedule`) sets the guidance strength inside the DMD loss, and `--cfg-mode` chooses where that guidance is applied. `--cfg-mode symmetric` (default) guides the one-step student prediction, the fake score head, and sampling in addition to the frozen teacher score; this matches the pre-`16ef65e` behavior and gives the better FID because the fixpoint stays at the conditional distribution and CFG sharpens at sample time. `--cfg-mode teacher_only` follows DMD2-main placement, guiding the frozen teacher score alone while the student and fake score run unguided. The recommended setting is `--cfg-scale 4.6 --cfg-schedule linear --cfg-mode symmetric`.

`--token-sample-size` subsamples raster positions for the distribution matching and fake score losses. It also controls the sampled positions for `--gan-domain latent_token`; image and latent-grid GANs still use the full generated grid.

Implemented entry points:

- `distill_dmd2/train.py`: DDP training with `torchrun`
- `distill_dmd2/cache_teacher_prefixes.py`: DDP teacher-prefix latent cache generation
- `distill_dmd2/sample_ddp.py`: DDP sampling with `torchrun`
- `distill_dmd2/distiller.py`: teacher-forced prefixes, cached teacher prefixes, real prefixes, CFG, distribution matching, fake score training
- `distill_dmd2/ar_utils.py`: AR backbone trainability, checkpoint, and DDP gradient helpers
- `distill_dmd2/heads.py`: one-step student head and fake score head
- `distill_dmd2/gan.py`: projection ResNet discriminator, discriminator builders, and adversarial losses

## Environment

Use the same CUDA/PyTorch/FlashAttention environment as SphereAR training. The code expects CUDA and NCCL for training and sampling.

Example package versions:

```bash
python -c "import torch; print(torch.__version__)"
python -c "import flash_attn; print(flash_attn.__version__)"
```

## Data Preparation

Prepare ImageNet training data as either the official training tar or an ImageFolder directory.

Tar layout:

```bash
export DATA_PATH=/path/to/ILSVRC2012_img_train.tar
```

Folder layout:

```bash
export DATA_PATH=/path/to/imagenet/train
```

When using the tar file, the dataloader creates an index file next to it:

```bash
/path/to/ILSVRC2012_img_train.tar.index
```

Make sure the directory containing the tar file is writable, or place the tar on local node storage before launching training.

For FID/IS evaluation, download the ImageNet 256 reference batch:

```bash
export REF_NPZ=/path/to/VIRTUAL_imagenet256_labeled.npz
wget -O $REF_NPZ \
  https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz
```

## Checkpoint Preparation

Prepare a pretrained SphereAR checkpoint containing either `ema` or `model` weights. The checkpoint is expected to include the VAE, AR trunk, and diffusion head; the distillation scripts do not load a separate VAE checkpoint.

Example with a local checkpoint:

```bash
export TEACHER_CKPT=/path/to/SphereAR_B.pt
```

Example download location:

- `SphereAR_B.pt`: https://huggingface.co/guolinke/SphereAR/blob/main/SphereAR_B.pt
- `SphereAR_L.pt`: https://huggingface.co/guolinke/SphereAR/blob/main/SphereAR_L.pt
- `SphereAR_H.pt`: https://huggingface.co/guolinke/SphereAR/blob/main/SphereAR_H.pt

Use the matching model name when launching distillation:

```bash
export MODEL=SphereAR-B
```

## Teacher Prefix Cache

Optionally generate a teacher prefix cache before training with `--prefix-mode teacher_cache`:

```bash
export TEACHER_CKPT=/path/to/SphereAR_B.pt
export DATA_PATH=/path/to/ILSVRC2012_img_train.tar
export TEACHER_CACHE=/path/to/cache/spherear_b_teacher_cfg4.6_steps100_n1281167
export MODEL=SphereAR-B

torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  distill_dmd2/cache_teacher_prefixes.py \
  --teacher-ckpt $TEACHER_CKPT \
  --cache-dir $TEACHER_CACHE \
  --data-path $DATA_PATH \
  --model $MODEL \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16
```

For 256x256, `patch_size=16`, and `latent_dim=16`, each float16 prefix latent
grid is `256 * 16 * 2 = 8192` bytes. Caching 1,281,167 ImageNet-scale prefixes
therefore takes about 9.8 GiB for latent arrays, plus labels and shard metadata;
budget roughly 10-11 GiB. The cache generator stores float16 latents by default.
Cache generation defaults to `--batch-size 256` per GPU.

## Training

Single-node 8-GPU A100 baseline example:

```bash
export DATA_PATH=/path/to/ILSVRC2012_img_train.tar
export TEACHER_CKPT=/path/to/SphereAR_B.pt
export RESULT_DIR=/path/to/runs/spherear_b_dmd2
export MODEL=SphereAR-B

torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  distill_dmd2/train.py \
  --teacher-ckpt $TEACHER_CKPT \
  --data-path $DATA_PATH \
  --results-dir $RESULT_DIR \
  --model $MODEL \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --global-batch-size 512 \
  --grad-accum-steps 1 \
  --student-lr 2e-6 \
  --fake-score-lr 2e-6 \
  --disc-lr 2e-6 \
  --dm-weight 1.0 \
  --gan-weight 3e-3 \
  --dfake-gen-update-ratio 5 \
  --prefix-mode real \
  --token-sample-size 256 \
  --cfg-scale 4.6 \
  --cfg-schedule linear \
  --gan-domain latent_grid \
  --disc-type resnet \
  --disc-dim 64 \
  --gan-loss non-saturating \
  --log-every 50 \
  --ckpt-every 1000 \
  --preview-every 1000 \
  --preview-num 16 \
  --preview-batch-size 8 \
  --tensorboard \
  --mixed-precision bf16
```

Multi-node example:

```bash
export DATA_PATH=/path/to/ILSVRC2012_img_train.tar
export TEACHER_CKPT=/path/to/SphereAR_B.pt
export RESULT_DIR=/path/to/runs/spherear_b_dmd2
export MODEL=SphereAR-B
export WORKER_NUM=2
export NODE_RANK=0
export WORKER_0_HOST=master.host
export WORKER_0_PORT=29500

torchrun --nproc_per_node=8 \
  --nnodes=$WORKER_NUM \
  --node_rank=$NODE_RANK \
  --master_addr=$WORKER_0_HOST \
  --master_port=$WORKER_0_PORT \
  distill_dmd2/train.py \
  --teacher-ckpt $TEACHER_CKPT \
  --data-path $DATA_PATH \
  --results-dir $RESULT_DIR \
  --model $MODEL \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --global-batch-size 512 \
  --grad-accum-steps 1 \
  --student-lr 2e-6 \
  --fake-score-lr 2e-6 \
  --disc-lr 2e-6 \
  --dm-weight 1.0 \
  --gan-weight 3e-3 \
  --dfake-gen-update-ratio 5 \
  --prefix-mode real \
  --token-sample-size 256 \
  --cfg-scale 4.6 \
  --cfg-schedule linear \
  --gan-domain latent_grid \
  --disc-type resnet \
  --disc-dim 64 \
  --gan-loss non-saturating \
  --log-every 50 \
  --ckpt-every 1000 \
  --preview-every 1000 \
  --preview-num 16 \
  --preview-batch-size 8 \
  --tensorboard \
  --mixed-precision bf16
```

Training writes checkpoints to:

```bash
$RESULT_DIR/last.pt
$RESULT_DIR/epoch_*.pt
```

The single-node command logs every 50 optimizer steps, overwrites `last.pt` every 1000 optimizer steps, and saves 16 preview PNGs plus a grid every 1000 optimizer steps. Training-time preview sampling does not run FID/IS.

Distillation training disables SphereAR `torch.compile` decorators by default. Use `--compile-model` only as an experimental ablation.

Resume from an existing run with optimizer, epoch, and step restored:

```bash
torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  distill_dmd2/train.py \
  --teacher-ckpt $TEACHER_CKPT \
  --data-path $DATA_PATH \
  --results-dir $RESULT_DIR \
  --resume $RESULT_DIR/last.pt \
  --model $MODEL \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --global-batch-size 512 \
  --grad-accum-steps 1 \
  --student-lr 2e-6 \
  --fake-score-lr 2e-6 \
  --disc-lr 2e-6 \
  --dm-weight 1.0 \
  --gan-weight 3e-3 \
  --dfake-gen-update-ratio 5 \
  --prefix-mode real \
  --token-sample-size 256 \
  --cfg-scale 4.6 \
  --cfg-schedule linear \
  --gan-domain latent_grid \
  --disc-type resnet \
  --disc-dim 64 \
  --gan-loss non-saturating \
  --log-every 50 \
  --ckpt-every 1000 \
  --preview-every 1000 \
  --preview-num 16 \
  --preview-batch-size 8 \
  --tensorboard \
  --mixed-precision bf16
```

Use `--init-from /path/to/last.pt` to initialize model weights from another distillation run while starting a fresh run from step 0.

Self-forcing second-stage example:

```bash
export DATA_PATH=/path/to/ILSVRC2012_img_train.tar
export TEACHER_CKPT=/path/to/SphereAR_B.pt
export STAGE1_CKPT=/path/to/runs/spherear_b_dmd2/last.pt
export RESULT_DIR=/path/to/runs/spherear_b_dmd2_self_forcing
export MODEL=SphereAR-B

torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  distill_dmd2/train.py \
  --teacher-ckpt $TEACHER_CKPT \
  --data-path $DATA_PATH \
  --results-dir $RESULT_DIR \
  --init-from $STAGE1_CKPT \
  --model $MODEL \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --global-batch-size 512 \
  --grad-accum-steps 1 \
  --student-lr 5e-7 \
  --fake-score-lr 5e-7 \
  --disc-lr 5e-7 \
  --dm-weight 1.0 \
  --gan-weight 3e-3 \
  --dfake-gen-update-ratio 5 \
  --self-forcing \
  --no-self-forcing-detach-cache \
  --token-sample-size 256 \
  --cfg-scale 4.6 \
  --cfg-schedule linear \
  --gan-domain latent_grid \
  --disc-type resnet \
  --disc-dim 64 \
  --gan-loss non-saturating \
  --log-every 50 \
  --ckpt-every 1000 \
  --preview-every 1000 \
  --preview-num 16 \
  --preview-batch-size 8 \
  --tensorboard \
  --mixed-precision bf16
```

The optional `--self-forcing-train-real-score --real-score-lr 5e-7` ablation can be added to this self-forcing command when testing whether the real score should adapt to the trainable AR backbone. It is intentionally omitted from the recommended command above.

## Sampling

Sample with the distilled student:

```bash
export TEACHER_CKPT=/path/to/SphereAR_B.pt
export DISTILL_CKPT=/path/to/runs/spherear_b_dmd2/last.pt
export SAMPLE_DIR=/path/to/samples
export MODEL=SphereAR-B
export RUN_NAME=spherear_b_dmd2_last_cfg4.6_seed99_n50000

torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
  distill_dmd2/sample_ddp.py \
  --teacher-ckpt $TEACHER_CKPT \
  --distill-ckpt $DISTILL_CKPT \
  --sample-dir $SAMPLE_DIR \
  --sample-name $RUN_NAME \
  --model $MODEL \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --per-proc-batch-size 32 \
  --num-fid-samples 50000 \
  --mixed-precision bf16 \
  --to-npz
```

The command writes PNGs and, with `--to-npz`, creates a `.npz` file for evaluation. Add `--keep-pngs` to retain the image folder after the `.npz` file is created.

## Evaluation

Run the evaluator on the generated `.npz`:

```bash
export REF_NPZ=/path/to/VIRTUAL_imagenet256_labeled.npz
export GEN_NPZ=$SAMPLE_DIR/$RUN_NAME.npz

python evaluator.py $REF_NPZ $GEN_NPZ
```

The evaluator follows the OpenAI guided-diffusion ImageNet reference batch protocol.
