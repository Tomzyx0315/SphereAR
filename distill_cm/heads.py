import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def scalar_timestep_embedding(t, dim, max_period=10000, time_factor=1.0):
    half = dim // 2
    t = time_factor * t.float()
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def pixel_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)


def _prepare_scalar(value, batch_size, device, dtype=torch.float32):
    if value is None:
        value = 1.0
    if not torch.is_tensor(value):
        value = torch.tensor(value, device=device, dtype=dtype)
    value = value.to(device=device, dtype=dtype)
    if value.ndim == 0:
        value = value.expand(batch_size)
    return value.reshape(batch_size)


class ScalarEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256, time_factor=1.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.time_factor = time_factor

    def forward(self, value):
        value_freq = scalar_timestep_embedding(
            value,
            self.frequency_embedding_size,
            time_factor=self.time_factor,
        )
        return self.mlp(value_freq)


class AdaptiveDoubleNormResBlock(nn.Module):
    def __init__(self, channels, adaptive_double_norm=True):
        super().__init__()
        self.adaptive_double_norm = adaptive_double_norm
        self.norm = nn.LayerNorm(channels, eps=1e-6, elementwise_affine=False)
        hidden_dim = int(channels * 1.5)
        self.w1 = nn.Linear(channels, hidden_dim * 2, bias=True)
        self.w2 = nn.Linear(hidden_dim, channels, bias=True)

    def forward(self, x, scale, shift, gate):
        if self.adaptive_double_norm:
            h = self.norm(x) * pixel_norm(1.0 + scale) + pixel_norm(shift)
        else:
            h = self.norm(x) * (1.0 + scale) + shift
        h1, h2 = self.w1(h).chunk(2, dim=-1)
        h = self.w2(F.silu(h1) * h2)
        return x + h * gate


class AdaptiveDoubleNormFinalLayer(nn.Module):
    def __init__(self, channels, out_channels, adaptive_double_norm=True):
        super().__init__()
        self.adaptive_double_norm = adaptive_double_norm
        self.norm_final = nn.LayerNorm(channels, eps=1e-6, elementwise_affine=False)
        self.ada_ln_modulation = nn.Linear(channels, channels * 2, bias=True)
        self.linear = nn.Linear(channels, out_channels, bias=True)

    def forward(self, x, y):
        scale, shift = self.ada_ln_modulation(y).chunk(2, dim=-1)
        if self.adaptive_double_norm:
            x = self.norm_final(x) * pixel_norm(1.0 + scale) + pixel_norm(shift)
        else:
            x = self.norm_final(x) * (1.0 + scale) + shift
        return self.linear(x)


class StabilizedMlpEncoder(nn.Module):
    def __init__(
        self,
        in_channels,
        model_channels,
        z_channels,
        num_res_blocks,
        num_ada_ln_blocks=2,
        grad_checkpointing=False,
        time_factor=8.0,
        guidance_embedding_size=256,
        guidance_time_factor=8.0,
        use_guidance_embedding=True,
        adaptive_double_norm=True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = in_channels
        self.num_res_blocks = num_res_blocks
        self.grad_checkpointing = grad_checkpointing
        self.use_guidance_embedding = use_guidance_embedding
        self.adaptive_double_norm = adaptive_double_norm

        self.time_embed = ScalarEmbedder(model_channels, time_factor=time_factor)
        if use_guidance_embedding:
            self.guidance_embed = ScalarEmbedder(
                model_channels,
                frequency_embedding_size=guidance_embedding_size,
                time_factor=guidance_time_factor,
            )
        else:
            self.guidance_embed = None
        self.cond_embed = nn.Linear(z_channels, model_channels)

        self.input_proj = nn.Linear(in_channels, model_channels)
        self.res_blocks = nn.ModuleList(
            [
                AdaptiveDoubleNormResBlock(
                    model_channels,
                    adaptive_double_norm=adaptive_double_norm,
                )
                for _ in range(num_res_blocks)
            ]
        )
        self.ada_ln_blocks = nn.ModuleList(
            [
                nn.Linear(model_channels, model_channels * 3, bias=True)
                for _ in range(num_ada_ln_blocks)
            ]
        )
        self.ada_ln_switch_freq = max(1, num_res_blocks // num_ada_ln_blocks)
        assert (
            num_res_blocks % self.ada_ln_switch_freq
        ) == 0, "num_res_blocks must be divisible by num_ada_ln_blocks"
        self.final_layer = AdaptiveDoubleNormFinalLayer(
            model_channels,
            self.out_channels,
            adaptive_double_norm=adaptive_double_norm,
        )

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)
        if self.guidance_embed is not None:
            nn.init.normal_(self.guidance_embed.mlp[0].weight, std=0.02)
            nn.init.normal_(self.guidance_embed.mlp[2].weight, std=0.02)

        for block in self.ada_ln_blocks:
            nn.init.constant_(block.weight, 0)
            nn.init.constant_(block.bias, 0)

        nn.init.constant_(self.final_layer.ada_ln_modulation.weight, 0)
        nn.init.constant_(self.final_layer.ada_ln_modulation.bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, t, c, guidance_scale=None):
        batch_size = x.shape[0]
        t = _prepare_scalar(t, batch_size, x.device)

        x = self.input_proj(x)
        t = self.time_embed(t)
        c = self.cond_embed(c)
        if self.guidance_embed is not None:
            guidance_scale = _prepare_scalar(guidance_scale, batch_size, x.device)
            s = self.guidance_embed(guidance_scale)
            y = F.silu(t + s + c)
        else:
            y = F.silu(t + c)

        scale, shift, gate = self.ada_ln_blocks[0](y).chunk(3, dim=-1)
        if self.grad_checkpointing and self.training:
            for i, block in enumerate(self.res_blocks):
                if i > 0 and i % self.ada_ln_switch_freq == 0:
                    ada_ln_block = self.ada_ln_blocks[i // self.ada_ln_switch_freq]
                    scale, shift, gate = ada_ln_block(y).chunk(3, dim=-1)
                x = checkpoint(block, x, scale, shift, gate, use_reentrant=False)
        else:
            for i, block in enumerate(self.res_blocks):
                if i > 0 and i % self.ada_ln_switch_freq == 0:
                    ada_ln_block = self.ada_ln_blocks[i // self.ada_ln_switch_freq]
                    scale, shift, gate = ada_ln_block(y).chunk(3, dim=-1)
                x = block(x, scale, shift, gate)

        return self.final_layer(x, y)


class LinearFlowConsistencyHead(nn.Module):
    """SphereAR latent-token consistency head for linear-flow sCD.

    SphereAR's teacher head is trained with ``x_t = (1 - t) noise + t x_0``
    and predicts ``dx_t / dt``. The student is trained from scratch by default,
    with a low-scale time embedding and adaptive double normalization. Flexible
    CFG mode adds guidance-scale conditioning; fixed CFG mode omits that
    embedding. Its consistency map is ``f = x_t + (1 - t) F``.
    """

    def __init__(
        self,
        teacher_head,
        time_factor=8.0,
        guidance_embedding_size=256,
        guidance_time_factor=8.0,
        use_guidance_embedding=True,
        adaptive_double_norm=True,
    ):
        super().__init__()
        teacher_net = teacher_head.net
        self.ch_target = teacher_head.ch_target
        self.net = StabilizedMlpEncoder(
            in_channels=teacher_net.in_channels,
            model_channels=teacher_net.model_channels,
            z_channels=teacher_net.cond_embed.in_features,
            num_res_blocks=teacher_net.num_res_blocks,
            num_ada_ln_blocks=len(teacher_net.ada_ln_blocks),
            grad_checkpointing=teacher_net.grad_checkpointing,
            time_factor=time_factor,
            guidance_embedding_size=guidance_embedding_size,
            guidance_time_factor=guidance_time_factor,
            use_guidance_embedding=use_guidance_embedding,
            adaptive_double_norm=adaptive_double_norm,
        )

    def forward(self, x_t, t, cond, guidance_scale=None):
        return self.net(x_t, t, cond, guidance_scale=guidance_scale)

    def consistency_output(self, x_t, t, cond, guidance_scale=None):
        batch_size = x_t.shape[0]
        t = _prepare_scalar(t, batch_size, x_t.device)
        velocity = self.net(x_t, t, cond, guidance_scale=guidance_scale)
        return x_t + (1.0 - t).view(-1, 1).to(dtype=x_t.dtype) * velocity

    @torch.no_grad()
    def sample(
        self,
        noise,
        cond,
        guidance_scale=1.0,
        sampling_steps=1,
        mid_t=0.5,
        project_fn=None,
    ):
        if sampling_steps not in (1, 2):
            raise ValueError(f"sampling_steps must be 1 or 2, got {sampling_steps}")
        t0 = torch.zeros(noise.shape[0], device=noise.device, dtype=torch.float32)
        pred = self.consistency_output(
            noise,
            t0,
            cond,
            guidance_scale=guidance_scale,
        )
        if sampling_steps == 1:
            return pred

        if not (0.0 < mid_t < 1.0):
            raise ValueError(f"mid_t must be in (0, 1), got {mid_t}")
        if project_fn is not None:
            pred = project_fn(pred)
        t_mid = torch.full(
            (noise.shape[0],),
            float(mid_t),
            device=noise.device,
            dtype=torch.float32,
        )
        mid_noise = torch.randn_like(pred)
        x_mid = (1.0 - mid_t) * mid_noise + mid_t * pred
        return self.consistency_output(
            x_mid,
            t_mid,
            cond,
            guidance_scale=guidance_scale,
        )


class AdaptiveWeighting(nn.Module):
    """Small log-weight network for the sCM adaptive weighting objective."""

    def __init__(
        self,
        hidden_size=128,
        embedding_size=128,
        time_factor=1.0,
        log_weight_clamp=10.0,
    ):
        super().__init__()
        self.embedding_size = embedding_size
        self.time_factor = time_factor
        self.log_weight_clamp = log_weight_clamp
        self.net = nn.Sequential(
            nn.Linear(embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 1),
        )
        self.initialize_weights()

    def initialize_weights(self):
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
        nn.init.constant_(self.net[-1].weight, 0)
        nn.init.constant_(self.net[-1].bias, 0)

    def forward(self, t):
        t = t.reshape(-1).float()
        emb = scalar_timestep_embedding(
            t,
            self.embedding_size,
            time_factor=self.time_factor,
        )
        log_weight = self.net(emb).squeeze(-1)
        if self.log_weight_clamp > 0:
            log_weight = log_weight.clamp(
                -self.log_weight_clamp, self.log_weight_clamp
            )
        return log_weight


class SCMModules(nn.Module):
    """DDP-friendly wrapper around the trainable sCM modules."""

    def __init__(self, head, weighting):
        super().__init__()
        self.head = head
        self.weighting = weighting

    def forward(self, x_t, t, cond, guidance_scale=None, return_log_weight=False):
        velocity = self.head(x_t, t, cond, guidance_scale=guidance_scale)
        if not return_log_weight:
            return velocity
        return velocity, self.weighting(t)
