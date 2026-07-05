import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from SphereAR.diff_head import FinalLayer, MlpEncoder, ResBlock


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
        tail_depth = max(1, int(round(total_blocks / 4)) + 1)
        if total_blocks > 1:
            tail_depth = min(tail_depth, total_blocks - 1)
        shared_depth = max(1, total_blocks - tail_depth)
        shared_ada_ln_blocks = self._safe_num_ada_ln_blocks(
            shared_depth, len(base_net.ada_ln_blocks)
        )
        self.shared_depth = shared_depth
        self.tail_depth = tail_depth

        self.net = MlpEncoder(
            in_channels=base_net.in_channels,
            model_channels=base_net.model_channels,
            z_channels=cond_dim,
            num_res_blocks=shared_depth,
            num_ada_ln_blocks=shared_ada_ln_blocks,
            grad_checkpointing=False,
        )
        self.net.time_embed = MeanFlowTimestepEmbedder(base_net.model_channels)
        self.u_tail = nn.ModuleList(
            [ResBlock(base_net.model_channels) for _ in range(tail_depth)]
        )
        self.v_tail = nn.ModuleList(
            [ResBlock(base_net.model_channels) for _ in range(tail_depth)]
        )
        self.u_tail_ada_ln_blocks = self._make_tail_ada_ln_blocks(
            base_net.model_channels, tail_depth
        )
        self.v_tail_ada_ln_blocks = self._make_tail_ada_ln_blocks(
            base_net.model_channels, tail_depth
        )
        self._initialize_tail(self.u_tail)
        self._initialize_tail(self.v_tail)
        self._initialize_tail_ada_ln(self.u_tail_ada_ln_blocks, gate_init=0.1)
        self._initialize_tail_ada_ln(self.v_tail_ada_ln_blocks, gate_init=0.1)
        self.v_final_layer = FinalLayer(base_net.model_channels, self.ch_target)
        self._initialize_final_layer(self.net.final_layer)
        self._initialize_final_layer(self.v_final_layer)
        self.requires_grad_(True)

    @staticmethod
    def _initialize_tail(blocks):
        for module in blocks.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    @staticmethod
    def _safe_num_ada_ln_blocks(num_blocks, preferred):
        preferred = min(max(1, preferred), num_blocks)
        for count in range(preferred, num_blocks + 1):
            switch_freq = max(1, num_blocks // count)
            if num_blocks % switch_freq == 0:
                return count
        return num_blocks

    @staticmethod
    def _make_tail_ada_ln_blocks(model_channels, tail_depth):
        return nn.ModuleList(
            [
                nn.Linear(model_channels, model_channels * 3, bias=True)
                for _ in range(tail_depth)
            ]
        )

    @staticmethod
    def _initialize_tail_ada_ln(blocks, gate_init=0.01):
        for block in blocks:
            nn.init.constant_(block.weight, 0)
            nn.init.constant_(block.bias, 0)
            channels = block.out_features // 3
            nn.init.constant_(block.bias[2 * channels :], gate_init)

    @staticmethod
    def _initialize_final_layer(final_layer):
        nn.init.constant_(final_layer.ada_ln_modulation.weight, 0)
        nn.init.constant_(final_layer.ada_ln_modulation.bias, 0)
        nn.init.normal_(final_layer.linear.weight, std=0.02)
        nn.init.constant_(final_layer.linear.bias, 0)

    def _trunk_modulation(self, y, block_idx):
        num_blocks = len(self.net.res_blocks)
        num_ada_ln = len(self.net.ada_ln_blocks)
        ada_idx = min(block_idx * num_ada_ln // num_blocks, num_ada_ln - 1)
        return self.net.ada_ln_blocks[ada_idx](y).chunk(3, dim=-1)

    def _run_trunk(self, x_t, scalar, cond):
        x = self.net.input_proj(x_t)
        t = self.net.time_embed(scalar)
        c = self.net.cond_embed(cond)

        y = F.silu(t + c)
        if self.net.grad_checkpointing and self.training:
            for i, block in enumerate(self.net.res_blocks):
                scale, shift, gate = self._trunk_modulation(y, i)
                x = checkpoint(block, x, scale, shift, gate, use_reentrant=False)
        else:
            for i, block in enumerate(self.net.res_blocks):
                scale, shift, gate = self._trunk_modulation(y, i)
                x = block(x, scale, shift, gate)
        return x, y

    def _run_tail(self, x, tail, ada_ln_blocks, y):
        if self.net.grad_checkpointing and self.training:
            for block, ada_ln_block in zip(tail, ada_ln_blocks):
                scale, shift, gate = ada_ln_block(y).chunk(3, dim=-1)
                x = checkpoint(block, x, scale, shift, gate, use_reentrant=False)
        else:
            for block, ada_ln_block in zip(tail, ada_ln_blocks):
                scale, shift, gate = ada_ln_block(y).chunk(3, dim=-1)
                x = block(x, scale, shift, gate)
        return x

    def forward(self, x_t, scalar, cond, mode="u"):
        scalar = scalar.to(dtype=torch.float32)
        x, y = self._run_trunk(x_t, scalar, cond)
        if mode == "u":
            u_x = self._run_tail(x, self.u_tail, self.u_tail_ada_ln_blocks, y)
            return self.net.final_layer(u_x, y)
        if mode == "v":
            v_x = self._run_tail(x, self.v_tail, self.v_tail_ada_ln_blocks, y)
            return self.v_final_layer(v_x, y)
        if mode == "both":
            u_x = self._run_tail(x, self.u_tail, self.u_tail_ada_ln_blocks, y)
            v_x = self._run_tail(x, self.v_tail, self.v_tail_ada_ln_blocks, y)
            return self.net.final_layer(u_x, y), self.v_final_layer(v_x, y)
        raise ValueError(f"Unknown MeanFlowHead mode: {mode}")
