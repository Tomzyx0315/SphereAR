from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from distill_baked_cfg.null_probe import NullResidualProbe


SINGLE_AR_STAGE2_MODE = "single_ar_dual_readout_adapters_v1"


class BottleneckAdapter(nn.Module):
    """A zero-initialized residual adapter for one frozen AR block."""

    def __init__(self, dim, bottleneck_dim=64):
        super().__init__()
        if bottleneck_dim <= 0:
            raise ValueError("adapter bottleneck_dim must be positive.")
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.down = nn.Linear(dim, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, dim)
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden):
        residual = self.up(F.silu(self.down(self.norm(hidden))))
        return hidden + residual


class NullAwareClassPrompt(nn.Module):
    """Fuse class and null embeddings into one zero-initialized AR prompt."""

    def __init__(self, dim, hidden_dim=512):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("prompt hidden_dim must be positive.")
        self.norm = nn.RMSNorm(dim * 3, eps=1e-6)
        self.fc1 = nn.Linear(dim * 3, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, conditional, unconditional):
        if conditional.shape != unconditional.shape:
            raise ValueError("Conditional and null class prompts must have equal shape.")
        features = torch.cat(
            [conditional, unconditional, conditional - unconditional], dim=-1
        )
        residual = self.fc2(F.silu(self.fc1(self.norm(features))))
        return conditional + residual


class SingleARStage2Student(nn.Module):
    """Trainable Stage-2 increments around a frozen conditional AR backbone.

    The expensive SphereAR backbone remains a single stream. Its base weights are
    frozen, while one residual adapter is trained after every Transformer block.
    Two cheap readouts reconstruct the teacher conditional and null features.
    """

    def __init__(
        self,
        condition_dim,
        num_layers,
        seq_len,
        adapter_dim=64,
        prompt_hidden_dim=512,
        readout_hidden_dim=512,
        readout_depth=2,
        readout_expansion=2.0,
    ):
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        self.condition_dim = condition_dim
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.adapter_dim = adapter_dim
        self.prompt_hidden_dim = prompt_hidden_dim
        self.readout_hidden_dim = readout_hidden_dim
        self.readout_depth = readout_depth
        self.readout_expansion = readout_expansion
        self.class_prompt = NullAwareClassPrompt(condition_dim, prompt_hidden_dim)
        self.adapters = nn.ModuleList(
            [BottleneckAdapter(condition_dim, adapter_dim) for _ in range(num_layers)]
        )
        self.conditional_readout = NullResidualProbe(
            condition_dim,
            seq_len,
            readout_hidden_dim,
            readout_depth,
            readout_expansion,
        )
        self.null_readout = NullResidualProbe(
            condition_dim,
            seq_len,
            readout_hidden_dim,
            readout_depth,
            readout_expansion,
        )

    def fused_class_tokens(self, backbone, class_id):
        batch = class_id.shape[0]
        null_id = torch.full_like(class_id, backbone.num_classes)
        conditional = backbone.cls_embedding(class_id).view(
            batch, backbone.cls_token_num, self.condition_dim
        )
        unconditional = backbone.cls_embedding(null_id).view_as(conditional)
        return self.class_prompt(conditional, unconditional)

    def _block_forward(self, layer, adapter, hidden, freqs):
        return adapter(layer(hidden, freqs))

    def real_prefix_states(self, backbone, class_id, real_latents, checkpointing=True):
        if len(backbone.layers) != self.num_layers:
            raise ValueError("Student adapter count does not match the AR backbone.")
        class_tokens = self.fused_class_tokens(backbone, class_id)
        prefix_tokens = backbone.proj_in(real_latents[:, :-1, :])
        hidden = backbone.emb_norm(torch.cat([class_tokens, prefix_tokens], dim=1))
        for layer, adapter in zip(backbone.layers, self.adapters):
            if checkpointing and self.training:
                block = partial(self._block_forward, layer, adapter)
                hidden = checkpoint(block, hidden, backbone.freqs_cis, use_reentrant=False)
            else:
                hidden = adapter(layer(hidden, backbone.freqs_cis))
        hidden = backbone.norm(hidden[:, -self.seq_len :, :])
        return hidden + backbone.pos_for_diff.weight

    def readout(self, shared_states, positions):
        if shared_states.ndim != 3 or shared_states.shape[1] != self.seq_len:
            raise ValueError("Expected shared states with [batch, position, channel].")
        positions = torch.as_tensor(
            positions, device=shared_states.device, dtype=torch.long
        )
        selected = shared_states[:, positions, :].permute(1, 0, 2).contiguous()
        num_pos, batch, channels = selected.shape
        flat = selected.reshape(num_pos * batch, channels)
        flat_positions = positions.repeat_interleave(batch)
        conditional = self.conditional_readout(flat, flat_positions)
        unconditional = self.null_readout(flat, flat_positions)
        return (
            conditional.view(num_pos, batch, channels),
            unconditional.view(num_pos, batch, channels),
        )

    def forward(self, backbone, class_id, real_latents, positions, checkpointing=True):
        shared = self.real_prefix_states(
            backbone, class_id, real_latents, checkpointing=checkpointing
        )
        conditional, unconditional = self.readout(shared, positions)
        return shared, conditional, unconditional

    def forward_onestep(self, backbone, tokens, start_pos, end_pos):
        """Run one cached step through the single adapted AR stream."""
        hidden = backbone.emb_norm(tokens)
        freqs = backbone.freqs_cis[start_pos:end_pos]
        for layer, adapter in zip(backbone.layers, self.adapters):
            hidden = adapter(
                layer.forward_onestep(hidden, freqs, start_pos, end_pos)
            )
        return backbone.norm(hidden)

