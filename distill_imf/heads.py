import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from SphereAR.diff_head import MlpEncoder, ResBlock


def meanflow_timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    t = t.float()
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class MeanFlowTimestepEmbedder(nn.Module):
    """iMeanFlow-style scalar embedder without SphereAR's 1000x time scaling."""

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.normal_(self.mlp[2].weight, std=0.02)
        nn.init.constant_(self.mlp[0].bias, 0)
        nn.init.constant_(self.mlp[2].bias, 0)

    def forward(self, t):
        t_freq = meanflow_timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class MeanFlowHead(nn.Module):
    """SphereAR latent-token iMF head with average-velocity and auxiliary heads."""

    def __init__(self, base_head):
        super().__init__()
        base_net = base_head.net
        self.ch_target = base_head.ch_target
        cond_dim = base_net.cond_embed.in_features
        total_blocks = base_net.num_res_blocks
        tail_depth = max(1, int(round(total_blocks / 4)))
        if total_blocks > 1:
            tail_depth = min(tail_depth, total_blocks - 1)
        shared_depth = max(1, total_blocks - tail_depth)
        self.shared_depth = shared_depth
        self.tail_depth = tail_depth

        self.net = MlpEncoder(
            in_channels=base_net.in_channels,
            model_channels=base_net.model_channels,
            z_channels=cond_dim,
            num_res_blocks=shared_depth,
            num_ada_ln_blocks=len(base_net.ada_ln_blocks),
            grad_checkpointing=False,
        )
        self.net.time_embed = MeanFlowTimestepEmbedder(base_net.model_channels)
        self.u_tail = nn.ModuleList(
            [ResBlock(base_net.model_channels) for _ in range(tail_depth)]
        )
        self.v_tail = nn.ModuleList(
            [ResBlock(base_net.model_channels) for _ in range(tail_depth)]
        )
        self._initialize_tail(self.u_tail)
        self._initialize_tail(self.v_tail)
        self.v_final_layer = deepcopy(self.net.final_layer)

    @staticmethod
    def _initialize_tail(blocks):
        for module in blocks.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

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
        return x, y, scale, shift, gate

    def _run_tail(self, x, tail, scale, shift, gate):
        if self.net.grad_checkpointing and self.training:
            for block in tail:
                x = checkpoint(block, x, scale, shift, gate, use_reentrant=False)
        else:
            for block in tail:
                x = block(x, scale, shift, gate)
        return x

    def forward(self, x_t, scalar, cond, mode="u"):
        scalar = scalar.to(dtype=torch.float32)
        x, y, scale, shift, gate = self._run_trunk(x_t, scalar, cond)
        if mode == "u":
            u_x = self._run_tail(x, self.u_tail, scale, shift, gate)
            return self.net.final_layer(u_x, y)
        if mode == "v":
            v_x = self._run_tail(x, self.v_tail, scale, shift, gate)
            return self.v_final_layer(v_x, y)
        if mode == "both":
            u_x = self._run_tail(x, self.u_tail, scale, shift, gate)
            v_x = self._run_tail(x, self.v_tail, scale, shift, gate)
            return self.net.final_layer(u_x, y), self.v_final_layer(v_x, y)
        raise ValueError(f"Unknown MeanFlowHead mode: {mode}")
