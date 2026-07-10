# SphereAR sCD Distillation

`distill_cm/` 只放 SphereAR diffusion head 的 sCD 蒸馏代码，不修改主目录代码。设计细节见 `DESIGN_TRACE.md`。

## 多卡训练推荐命令

```shell
torchrun --nproc_per_node=8 distill_cm/train.py \
  --model SphereAR-B \
  --teacher-ckpt /path/to/SphereAR_B.pt \
  --data-path /path/to/ILSVRC2012_img_train.tar \
  --data-index-path /path/to/scd_results/data_index \
  --results-dir /path/to/scd_results \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --global-batch-size 512 \
  --grad-accum-steps 1 \
  --max-steps 250000 \
  --lr 3e-6 \
  --min-lr 1e-7 \
  --warmup-steps 20000 \
  --decay-start 20000 \
  --weight-decay 0.0 \
  --beta1 0.9 \
  --beta2 0.99 \
  --adam-eps 1e-11 \
  --max-grad-norm 1.0 \
  --target-ema 0.0 \
  --proposal-mean -0.8 \
  --proposal-std 1.6 \
  --prior-weighting linear \
  --tangent-norm normalize \
  --tangent-norm-eps 0.1 \
  --tangent-warmup-steps 10000 \
  --guidance-mode fixed \
  --fixed-guidance-scale 2.0 \
  --head-time-factor 8.0 \
  --token-sample-size 0 \
  --aug-ratio 0.0 \
  --preview-every 1000 \
  --preview-num 16 \
  --preview-sampling-steps 2 \
  --preview-mid-t 0.33729546931572085 \
  --mixed-precision bf16
```

训练中不测 FID，只在 `results-dir/previews/` 下保存样例图和 grid。
`--data-index-path` 需要指向可写位置；如果不传，tar 数据集默认使用 `<results-dir>/data_index`。

## 恢复训练

使用和上面相同的训练参数，并额外加 `--resume` 指向蒸馏 checkpoint：

```shell
torchrun --nproc_per_node=8 distill_cm/train.py \
  --model SphereAR-B \
  --teacher-ckpt /path/to/SphereAR_B.pt \
  --data-path /path/to/ILSVRC2012_img_train.tar \
  --data-index-path /path/to/scd_results/data_index \
  --results-dir /path/to/scd_results \
  --resume /path/to/scd_results/last.pt \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --global-batch-size 512 \
  --max-steps 200000
```

## 采样

```shell
torchrun --nproc_per_node=8 distill_cm/sample_ddp.py \
  --model SphereAR-B \
  --teacher-ckpt /path/to/SphereAR_B.pt \
  --distill-ckpt /path/to/scd_results/last.pt \
  --sample-dir samples \
  --image-size 256 \
  --patch-size 16 \
  --latent-dim 16 \
  --per-proc-batch-size 256 \
  --num-fid-samples 50000 \
  --sampling-steps 2 \
  --mid-t 0.33729546931572085 \
  --mixed-precision bf16 \
  --to-npz
```

fixed-guidance checkpoint 的采样会使用训练时保存的固定 CFG scale，`sample_ddp.py` 里的 `--cfg-scale` / `--cfg-schedule` 只对 flexible-guidance checkpoint 生效。去掉 `--to-npz` 会保留 PNG 文件夹；保留 `--to-npz` 会生成 `.npz`，默认删除中间 PNG，除非再加 `--keep-pngs`。
