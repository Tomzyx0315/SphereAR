from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from SphereAR.diff_head import MlpEncoder, TimestepEmbedder


class MeanFlowHead(nn.Module):
    """SphereAR latent-token iMF head with average-velocity and auxiliary heads."""

    def __init__(self, base_head):
        super().__init__()
        base_net = base_head.net
        self.ch_target = base_head.ch_target
        cond_dim = base_net.cond_embed.in_features

        self.net = MlpEncoder(
            in_channels=base_net.in_channels,
            model_channels=base_net.model_channels,
            z_channels=cond_dim,
            num_res_blocks=base_net.num_res_blocks,
            num_ada_ln_blocks=len(base_net.ada_ln_blocks),
            grad_checkpointing=False,
        )
        self.v_final_layer = deepcopy(self.net.final_layer)
        self.omega_embed = TimestepEmbedder(cond_dim)
        self.t_min_embed = TimestepEmbedder(cond_dim)
        self.t_max_embed = TimestepEmbedder(cond_dim)

    def _condition(self, cond, omega, t_min, t_max):
        if omega is None:
            omega = torch.ones(cond.shape[0], device=cond.device, dtype=torch.float32)
        if t_min is None:
            t_min = torch.zeros(cond.shape[0], device=cond.device, dtype=torch.float32)
        if t_max is None:
            t_max = torch.ones(cond.shape[0], device=cond.device, dtype=torch.float32)

        omega = omega.to(device=cond.device, dtype=torch.float32).clamp_min(1e-6)
        t_min = t_min.to(device=cond.device, dtype=torch.float32)
        t_max = t_max.to(device=cond.device, dtype=torch.float32)
        omega_feat = 1.0 - 1.0 / omega
        return (
            cond
            + self.omega_embed(omega_feat)
            + self.t_min_embed(t_min)
            + self.t_max_embed(t_max)
        )

    def _run_trunk(self, x_t, scalar, cond):
        x = self.net.input_proj(x_t)
        t = self.net.time_embed(scalar)
        c = self.net.cond_embed(cond)

        y = F.silu(t + c)
        scale, shift, gate = self.net.ada_ln_blocks[0](y).chunk(3, dim=-1)
        if self.net.grad_checkpointing and self.training:
            for i, block in enumerate(self.net.res_blocks):
                if i > 0 and i % self.net.ada_ln_switch_freq == 0:
                    ada_ln_block = self.net.ada_ln_blocks[
                        i // self.net.ada_ln_switch_freq
                    ]
                    scale, shift, gate = ada_ln_block(y).chunk(3, dim=-1)
                x = checkpoint(block, x, scale, shift, gate, use_reentrant=False)
        else:
            for i, block in enumerate(self.net.res_blocks):
                if i > 0 and i % self.net.ada_ln_switch_freq == 0:
                    ada_ln_block = self.net.ada_ln_blocks[
                        i // self.net.ada_ln_switch_freq
                    ]
                    scale, shift, gate = ada_ln_block(y).chunk(3, dim=-1)
                x = block(x, scale, shift, gate)
        return x, y

    def forward(self, x_t, scalar, cond, mode="u", omega=None, t_min=None, t_max=None):
        cond = self._condition(cond, omega, t_min, t_max)
        scalar = scalar.to(dtype=torch.float32)
        x, y = self._run_trunk(x_t, scalar, cond)
        if mode == "u":
            return self.net.final_layer(x, y)
        if mode == "v":
            return self.v_final_layer(x, y)
        if mode == "both":
            return self.net.final_layer(x, y), self.v_final_layer(x, y)
        raise ValueError(f"Unknown MeanFlowHead mode: {mode}")
