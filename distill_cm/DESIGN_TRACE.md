# SphereAR sCD Design Trace

本文档记录 `distill_cm/` 里从训练启动到 preview 采样的主要设计点，以及每个设计的来源。它的目标不是复述代码，而是把“为什么这么选”整理成可以逐项审查和修改的表。

## 来源标签

| 标签 | 含义 |
| --- | --- |
| SphereAR | 直接沿用 SphereAR 代码库或 `README_original.md` 的训练/采样约定。 |
| sCM | 来自 `sCM.pdf` 中 stabilized consistency model / sCD 的训练设计或推荐设置。 |
| CM | 来自原 consistency model 代码库或 Song et al. consistency sampler 的通用采样结构；这里仅保留 sCM 没有否定的采样思想。 |
| sCM -> SphereAR | sCM 的设计需要迁移到 SphereAR 的线性 latent-token flow 后使用，包含变量替换或符号推导。 |
| User override | 用户明确指定，与论文默认或原代码默认不同。 |
| Engineering glue | 为了把两套代码接起来所需的工程选择，不声称是论文贡献。 |

## 训练入口与全局运行

| 阶段 | 设计点 | 当前选择 | 选择来源 | 说明 / 代码位置 |
| --- | --- | --- | --- | --- |
| 启动 | 训练用 `torchrun` / DDP | `distill_cm/train.py` 从 `RANK/WORLD_SIZE/LOCAL_RANK` 初始化 NCCL DDP | SphereAR + Engineering glue | SphereAR 主训练脚本也是分布式训练；这里单独写入口，避免改主目录。 |
| CUDA | 只支持 CUDA 训练 | `assert torch.cuda.is_available()` | SphereAR + Engineering glue | Teacher/AR/VAE/head 都按 GPU 训练路径组织。 |
| 编译 | 默认关闭 `torch.compile` | 未传 `--compile-model` 时把 `torch.compile` 替换成 identity | Engineering glue | SphereAR 模型中有 compile 装饰；蒸馏开发期默认关闭，降低调试和环境风险。 |
| 随机种子 | rank 相关 seed | `global_seed * world_size + rank` | SphereAR | 保持各 rank 数据/噪声不同。 |
| 精度 | 默认 bf16 autocast | `--mixed-precision bf16` | SphereAR + Engineering glue | SphereAR 训练常用混合精度；sCM 论文设置不强绑定这里的 PyTorch dtype。 |
| batch | 默认 global batch 512 | `--global-batch-size 512`，支持梯度累积 | SphereAR + sCM | SphereAR README 原训练示例使用 512；sCM ImageNet 设置也偏大 batch。 |
| 日志 | rank 0 写 logger / TensorBoard | `log_every=100`，只在 log step 同步详细 metrics | SphereAR + Engineering glue | 训练监控保留 loss、t、guidance、tangent、各 velocity RMS 等 sCD 相关量；避免每 step `.item()` 造成 GPU/CPU 同步。 |

## Teacher 与可训练模块

| 阶段 | 设计点 | 当前选择 | 选择来源 | 说明 / 代码位置 |
| --- | --- | --- | --- | --- |
| Teacher 加载 | 优先加载 EMA | checkpoint 有 `ema` 且未传 `--teacher-no-ema` 时用 EMA | SphereAR | SphereAR 原训练保存 EMA，采样通常使用 EMA 权重。 |
| Teacher 状态 | 完全冻结 | `teacher.eval()`，`requires_grad(False)`，VAE/head eval | SphereAR + sCM | 蒸馏 teacher 不更新；sCD 只训练 consistency head 与 weighting。 |
| Student head 初始化 | 从头随机初始化 | 不从 teacher diffusion head resume | User override | sCM 论文中可从 teacher/EMA 初始化 CM；用户明确要求 student head 从头训。 |
| Student 架构骨架 | 复用 teacher head 维度 | 输入维度、hidden channels、res block 数、条件维度从 `teacher.head.net` 读取 | SphereAR -> sCM | 保证 head 能接 SphereAR latent token 和 AR condition；内部模块换成 sCM 稳定化 head。 |
| 时间 embedding | `time_factor=8` | `--head-time-factor 8.0` | sCM + User override | 用户要求使用 sCM trick，不做 TrigFlow；保留稳定低频时间条件。 |
| Guidance mode | 默认固定 CFG scale | `--guidance-mode fixed --fixed-guidance-scale 2.0`，student head 不创建 `guidance_embed` | User override + sCM ablation | 用户决定关闭 flexible CFG；teacher target 仍用固定 CFG velocity，但 student 只学习这个固定 guidance 下的 head。`flexible` 模式保留作兼容/对照。 |
| Adaptive double norm | 默认开启 | `AdaptiveDoubleNormResBlock/FinalLayer` 中对 scale/shift 做 pixel norm | sCM | 用户要求实现；可用 `--no-adaptive-double-norm` 关闭做 ablation。 |
| Target head | stopgrad target | 独立 target head 初始化为 online head；默认 `target_ema=0` | sCM -> Engineering glue | sCD 需要 `theta-` / stopgrad 目标。默认 0 最接近 same-step stopgrad；EMA 只是可选工程开关。 |
| Adaptive weighting | 训练 log-weight 网络 | `AdaptiveWeighting(t)` 输出 `log_weight` | sCM | 对应 sCM 的 adaptive weighting objective。 |

## 数据与 clean-prefix conditioning

| 阶段 | 设计点 | 当前选择 | 选择来源 | 说明 / 代码位置 |
| --- | --- | --- | --- | --- |
| Dataset 构造 | 仍用 SphereAR dataset | `build_dataset(args)` | SphereAR | 复用 tar/index、class label、resolution、crop 工具。 |
| Tar index 位置 | 放到可写目录 | `--data-index-path`；未传时默认 `<results-dir>/data_index` | SphereAR + Engineering glue | SphereAR `ImageNetTarDataset` 支持单独 index path。服务器上 `data_path` 可能只读，所以 distill 入口不让默认 `.index` 写到 tar 旁边。 |
| Tar index 构建 | rank 0 先构建，其它 rank 等待 | `prepare_data_index()` 后 `dist.barrier()` | Engineering glue | 避免多卡第一次启动同时写同一个 index 文件。 |
| 预处理默认 | center crop，无 horizontal flip | `--aug-ratio 0.0`，默认不 flip | sCM + SphereAR | SphereAR dataset 默认有随机 flip；sCM ImageNet 设置强调无 augmentation/flip，所以这里包了一层 `SCMPreprocessDataset`。 |
| 可选 augmentation | 可显式打开 flip/crop | `--allow-horizontal-flip`，`--aug-ratio > 0` | Engineering glue | 作为 ablation 开关，不是默认设计。 |
| Clean latents | clean image 输入 VAE | `teacher.vae.encode(images)` 得到 clean latents | User override + SphereAR | 用户指定 teacher conditioning vector 用 clean output，即 clean image 进 teacher AR backbone。 |
| Prefix 模式 | 只有 real mode | clean latents 前缀并行送入 frozen AR backbone | User override + SphereAR | 不实现 fake prefix / teacher forcing；不是 `teacher_forced_conditions()` 那类路径。 |
| 条件并行化 | 一次得到所有位置 condition | `class_tokens + proj_in(clean_latents[:, :-1]) -> layers -> norm -> pos_for_diff` | SphereAR | 与 SphereAR AR backbone 的 token 排列一致，只是训练时用 clean prefix 并行算所有位置。 |
| Null condition | cond/null 合成一个 AR batch | `[class_id, null_class]` 与重复 clean prefix 拼成 `2B` batch，只跑一次 frozen AR backbone | SphereAR + sCM + Engineering glue | CFG teacher velocity 需要 cond/uncond 两个条件；clean prefix 完全相同，所以合并 batch 减少一次完整 AR forward。 |
| Token 采样 | 默认所有 raster positions | `--token-sample-size 0` 表示全位置；正数为随机子集 | SphereAR + Engineering glue | SphereAR head 是 per-token diffusion head；子采样只是显存优化，不是论文默认。 |

## sCD 训练目标

| 阶段 | 设计点 | 当前选择 | 选择来源 | 说明 / 代码位置 |
| --- | --- | --- | --- | --- |
| Flow path | 使用 SphereAR 线性路径 | `x_t = (1 - t) * noise + t * x0` | SphereAR + User override | SphereAR teacher head 原训练就是该路径；用户说不做 TrigFlow。 |
| Teacher 目标类型 | raw teacher velocity | 直接调用 `teacher.head.net(x_t, t, cond)` | SphereAR + User override | 不使用 SphereAR sampling 里的 Euler-Maruyama score/drift 修正。 |
| Time proposal | sCM 推荐 proposal | `log_tan ~ N(-0.8, 1.6^2)`，`t = sigmoid(-log_tan)` | sCM -> SphereAR | 用户澄清 proposal 用 sCM 推荐值。映射使用 SphereAR 线性路径的 `tan(angle)=(1-t)/t`。 |
| Time clamp | 避开端点 | 默认 `t in [1e-4, 1-1e-4]` | Engineering glue | 防止端点处 JVP/权重/采样数值问题。 |
| CFG 训练 | 固定 guidance scale | 默认 `s=2.0`；flexible ablation 可设 `s ~ Uniform(train_guidance_min, train_guidance_max)` | User override + sCM | 默认 teacher raw CFG velocity 为 `uncond + 2*(cond - uncond)`；student/target head 不接收 CFG scale 输入。 |
| Student 输出 | velocity-like `F_theta` | head 预测和 teacher 同维度 velocity | SphereAR -> sCM | 为了兼容 SphereAR diffusion head 接口，同时构造 consistency map。 |
| Consistency map | 线性 flow 版本 | fixed 默认 `f_theta(x_t,t,c)=x_t+(1-t)F_theta(x_t,t,c)`；flexible 为 `f_theta(x_t,t,c,s)` | sCM -> SphereAR | 对应 SphereAR 线性路径：在 `t=1` 时输出应接近 clean latent。 |
| Target tangent | 用缩放后的 JVP 算目标切向 | `torch.func.jvp(F^-, (x_t,t), ((1-t)teacher_velocity, 1-t))` | sCM -> SphereAR | 等价于 `df^-/dt=v_T-F^-+(1-t)dF^-/dt`，并把 `(1-t)` 提前放进 JVP tangent，贴近 sCM 的 JVP rearrangement 稳定化思路。 |
| Tangent warmup | 前 10k step warmup | `warmup_ratio=min(step/10000,1)` | sCM | 用户要求实现 sCM trick。 |
| Prior weighting | 默认 linear 迁移版 | `g = t * df^-/dt` | sCM -> SphereAR | sCM TrigFlow prior 是 `1/(sigma_d tan(angle))`；线性路径下 `tan=(1-t)/t`。SphereAR 的 `t` 是 noise-to-data，和 sCM data-to-noise 时间方向相反，所以这里使用正号。 |
| Prior ablation | 可关闭 prior weighting | `--prior-weighting none` 使用 `g=(1-t)df^-/dt` | Engineering glue | 因用户说 prior weighting 需要想清楚，保留开关便于实验。 |
| Tangent normalization | 默认 normalize | `g / (||g|| + 0.1)` | sCM | 用户要求；`0.1` 对应 sCM tangent norm 常用设置。 |
| Tangent clip | 可选 clip | `--tangent-norm clip --tangent-clip 1.0` | sCM / Engineering glue | 作为 ablation，不是默认。 |
| Loss | adaptive weighted MSE | `exp(w(t))*||F_theta-F^- - g||^2/D - w(t)` | sCM -> SphereAR | 训练的是 student velocity output；weighting 网络也一起训练。 |
| Target 更新 | 每 step 更新 stopgrad target | 默认 `target_ema=0`，可设 EMA | sCM + Engineering glue | 0 表示直接复制 online 到 target，保持 stopgrad 语义；EMA 是稳定性开关。 |

## 优化、checkpoint 与训练期间 preview 调度

| 阶段 | 设计点 | 当前选择 | 选择来源 | 说明 / 代码位置 |
| --- | --- | --- | --- | --- |
| Optimizer | AdamW | `lr=3e-6`，`betas=(0.9,0.99)`，`eps=1e-11`，`weight_decay=0` | sCM + SphereAR | 学习率和 Adam 细节偏 sCM；参数分组和 fused AdamW 检测沿用 SphereAR 风格。 |
| LR schedule | warmup + cosine | `warmup_steps=20000`，`decay_start=20000`，`max_steps=200000` | SphereAR + sCM | 调度函数沿 SphereAR；默认步数/低 lr 按 sCM 蒸馏习惯设置。 |
| 梯度裁剪 | 默认 clip global norm | `--max-grad-norm 1.0` | SphereAR | SphereAR 主训练也裁剪梯度。 |
| DDP 同步 | 梯度累积时 no_sync | 只有最后一个 microbatch 同步梯度 | Engineering glue | 保证 global batch 语义。 |
| Checkpoint | 保存 last/prev 和周期 epoch | `last.pt` 覆盖前先移到 `prev.pt`；`keep_freq` 保存 epoch ckpt | SphereAR + Engineering glue | checkpoint 内含 `scm_head`、`weighting`、`target_head`、optimizer、args。 |
| Resume | 只 resume distill state | `--resume` 加载 sCM modules、target、optimizer、epoch/step | Engineering glue | 不从 teacher diffusion head 初始化；resume 只用于继续已有 distill run。 |
| 训练评估 | 不测 FID | 训练中没有 FID 调用 | User override | 用户要求训练时不测 FID，只周期性采样例图。 |
| Preview 触发 | rank 0 周期保存样例 | `--preview-every 1000`，`--preview-num 16` | User override + Engineering glue | 所有 rank barrier；rank 0 生成 PNG 和 `grid.png`。 |
| Preview CFG | fixed checkpoint 使用内置 CFG | fixed 默认忽略 preview CFG schedule，使用 `fixed_guidance_scale=2.0` | User override + SphereAR | student head 已经内置固定 CFG，preview 不再后验调 guidance；flexible checkpoint 仍可用 `--preview-cfg-scale` / schedule。 |
| Preview seed | step 相关固定随机性 | `preview_seed + step` | Engineering glue | 让不同 step 样例不同，同时可复现。 |

## 三个 loss/trick 的具体选择

这里把 `adaptive weighted MSE`、`tangent normalization`、`prior weighting` 拆开写。它们都作用在同一个 sCD correction `g` 周围，但含义不同，当前实现顺序是：

```text
1. 用 target head 和 teacher velocity 算 df^-/dt
2. 做 tangent warmup
3. 把 sCM prior weighting 迁移成 SphereAR linear-flow coefficient，得到 g
4. 对 g 做 tangent normalization
5. 用 adaptive weighted MSE 训练 F_theta 和 w_phi
```

| 对象 | 当前公式 | 来源 | 为什么这样选 |
| --- | --- | --- | --- |
| SphereAR linear path | `x_t=(1-t)z+t x0`，teacher raw velocity `v_T=dx_t/dt` | SphereAR + User override | SphereAR diffusion head 原训练就是线性 path；用户要求不做 TrigFlow、不用 Euler-Maruyama drift。 |
| Student consistency map | `f_theta=x_t+(1-t)F_theta(x_t,t,c,s)` | sCM -> SphereAR | 对线性 path，`t=0` 是噪声端，`t=1` 是 clean latent 端；令 clean 输出由 `x+(1-t)F` 给出，采样时一步从 `t=0` 到 clean。 |
| Target tangent | `df^-/dt = v_T - F^- + (1-t) dF^-/dt` | sCM -> SphereAR | 对 `f^-=x+(1-t)F^-` 沿 `(dx/dt,dt/dt)=(v_T,1)` 求导。代码等价地对 `F^-` 做 JVP，tangent 为 `((1-t)v_T,1-t)`，避免未缩放的 `dF/dt` 中间量。 |
| Tangent warmup | `df_warm = v_T - F^- + r(1-t)dF^-/dt`，`r=min(step/10000,1)` | sCM -> SphereAR | sCM Algorithm 1 逐渐打开 JVP/time-derivative 部分；早期先用稳定的 `v_T-F^-`。 |
| 无 prior 的 correction | `g=(1-t) df_warm` | continuous-time CM -> SphereAR | CM 原时间是 data-to-noise，而 SphereAR `t` 是 noise-to-data。把时间反向后，MSE 写成 `||F_theta-F^- - g||^2` 时梯度匹配要求 `g=(1-t)df^-/dt`。 |
| sCM prior 迁移 | `p(t)=1/tan(angle)`，SphereAR 中 `tan(angle)=(1-t)/t` | sCM -> SphereAR | sCM 的 prior 是 `1/(sigma_d tan(angle))`。SphereAR VAE latent 已 normalize，当前取 `sigma_d≈1`；线性 path 的 noise/data 比是 `(1-t)/t`。 |
| 默认 correction | `g=t df_warm` | sCM -> SphereAR | 加 prior 后 coefficient 是 `p(t)(1-t)=t`。正号来自 SphereAR noise-to-data 时间方向；这是当前实现里最重要的 SphereAR 线性时间迁移点。 |
| Tangent normalization | `g <- g/(||g||_2+c)`，`c=0.1` | sCM | 按 sCM Algorithm 1，在 prior/warmup 得到 `g` 后归一化。当前 norm 是每个 latent token 的 feature 维 L2 norm，不归一化 teacher velocity 或 MSE residual。 |
| Adaptive weighted MSE | `L=exp(w_phi(t))*||F_theta-F^- - g||^2/D - w_phi(t)` | sCM | 这是 sCM Eq. 8 / Algorithm 1 的 adaptive weighting：`w_phi` 是可学习 log precision，不是手工 time weight。固定 residual 时最优满足 `exp(w_phi)≈D/||residual||^2`，减少不同 time 的 loss 尺度差。 |
| 实现中的保护 | `log_weight` clamp 到 `[-10,10]`，prior 可设 `none` | Engineering glue | clamp 防止 early training 权重爆炸；`--prior-weighting none` 保留给 ablation，因为 linear-flow prior 是迁移推导，不是论文直接覆盖的设置。 |

## Preview 采样流程

| 阶段 | 设计点 | 当前选择 | 选择来源 | 说明 / 代码位置 |
| --- | --- | --- | --- | --- |
| 采样入口 | 使用训练中的 online head | preview 暂时 `eval()` SCM modules，结束后恢复状态 | Engineering glue | 不额外加载 checkpoint，直接看当前 student 质量。 |
| 类别 | 随机 class label | `torch.randint(0, num_classes)` | SphereAR | 与 SphereAR class-conditional 采样接口一致。 |
| AR 生成 | 逐位置自回归 | 使用 teacher frozen AR backbone 和 KV cache | SphereAR | Head 被蒸馏成 CM，但 raster token 仍按 SphereAR AR 顺序生成。 |
| 条件向量 | 采样时用已生成 prefix | 第 0 位置用 class tokens，之后用上一 token 的 `proj_in(last_pred)` | SphereAR | preview 是实际生成流程，不是 clean-prefix 训练模式。 |
| CFG schedule | fixed checkpoint 不使用 schedule | fixed 模式每个 token 都用训练固定 `s=2.0`；flexible 模式才用 `cfg_scale/schedule` | User override + SphereAR + sCM | 关闭 flexible CFG 后，采样 CFG 不再是可调条件。 |
| 初始噪声 | 每个 token 从标准高斯开始 | `noise ~ N(0,I)` | SphereAR + CM | 一步 consistency sampling 从最大噪声端开始。 |
| 一步 sampler | 直接 consistency output | `pred = x + (1-t)F(x,t)` at `t=0` | sCM -> SphereAR | 线性路径下 `t=0` 是 pure noise，输出 clean latent 估计。 |
| 两步 sampler | denoise -> re-noise -> denoise | 先一步预测，再把预测 re-noise 到 `mid_t`，再输出一次 | CM / sCM -> SphereAR | sCM 采用 Song et al. two-step consistency sampler；这里用 SphereAR 线性 noising path。 |
| Two-step mid time | 默认映射 sCM `t=1.1` | `mid_t=0.33729546931572085` | sCM -> SphereAR | 用 `linear_t=1/(1+tan(1.1))` 迁移 TrigFlow angle 到线性 data-time。 |
| Two-step 投影 | re-noise 前 VAE normalize | `project_fn=teacher.vae.normalize` | SphereAR + Engineering glue | SphereAR 采样每个 token 后会 normalize latent；中间 clean 预测也按同一约束投影。 |
| 生成 token 归一化 | 每个预测 token normalize | `teacher.vae.normalize(pred.view(bsz,1,-1))` | SphereAR | 与 SphereAR `head_sample` 后处理一致。 |
| Decode | teacher VAE decode | `teacher.vae.decode(latents)` | SphereAR | Student 只替换 diffusion head，不替换 VAE。 |
| 保存 | PNG + grid | 每张 `000.png` 等，另存 `grid.png` | User override + Engineering glue | preview 只看样例图，不生成 FID npz。 |

## 明确没有采用的点

| 设计点 | 当前处理 | 来源判断 | 原因 |
| --- | --- | --- | --- |
| TrigFlow | 不实现 | User override | 用户明确要求不做 TrigFlow；代码使用 SphereAR 线性 flow path。 |
| Teacher-forcing / fake prefix mode | 不实现 | User override | 训练 conditioning 只有 real mode：clean image -> clean latents -> frozen AR backbone。 |
| 从 teacher diffusion head 初始化 student | 不实现 | User override vs sCM | sCM 可从已有模型初始化，但用户希望 student head 从头训。 |
| SphereAR Euler-Maruyama sampling drift | 不用于 teacher 监督 | User override vs SphereAR sampling | 蒸馏目标使用 raw teacher velocity，不用 score correction drift。 |
| 训练期间 FID | 不实现 | User override | 训练只保存 preview 样例；FID/npz 采样留给独立 `sample_ddp.py`。 |
| 原 CM 离散 scale schedule 训练 | 不采用 | sCM | sCM 改为连续时间 sCD/JVP tangent；这里避免把旧 CM 训练 schedule 混进来。 |

## 需要继续实验确认的设计

| 设计点 | 当前默认 | 为什么还不完全确定 | 建议实验 |
| --- | --- | --- | --- |
| `prior_weighting=linear` | 开启 | 这是把 sCM TrigFlow prior 迁移到 SphereAR 线性路径的推导，不是论文中直接给出的公式。 | 与 `--prior-weighting none` 对比 loss 稳定性和 preview 质量。 |
| `target_ema=0` | same-step stopgrad | sCD 算法强调 stopgrad target；EMA 可能更稳但会偏离默认推导。 | 试 `0`、`0.999`、`0.9999`。 |
| token 子采样 | 默认全 token | 正数子采样是显存优化，会改变每 step 的 token 覆盖和梯度噪声。 | 只有显存不够时再开，记录 sample size。 |
| bf16 训练 | 默认 bf16 | SphereAR 环境友好，但 sCM 论文设置和硬件可能不同。 | 若 loss/JVP 不稳，试 `--mixed-precision none`。 |
| fixed CFG scale | 默认 2.0 | 这是用户指定的固定 teacher CFG target；不是 sCM flexible CFG 默认。 | 对比 `fixed_guidance_scale` 1.5、2.0、3.0。 |
| two-step mid time | 0.33729546931572085 | 来自 angle matching，不是线性 flow 下重新搜索得到。 | 以 preview/FID 后验搜索 `mid_t`。 |
