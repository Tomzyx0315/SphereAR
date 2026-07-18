import torch
import torch.nn as nn
import torch.nn.functional as F


NULL_PROBE_MODE = "single_ar_null_residual_probe_v1"


class ResidualMLPBlock(nn.Module):
    def __init__(self, hidden_dim, expansion=2.0):
        super().__init__()
        inner_dim = int(hidden_dim * expansion)
        self.norm = nn.RMSNorm(hidden_dim, eps=1e-6)
        self.fc1 = nn.Linear(hidden_dim, inner_dim * 2)
        self.fc2 = nn.Linear(inner_dim, hidden_dim)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        gate, value = self.fc1(x).chunk(2, dim=-1)
        return residual + self.fc2(F.silu(gate) * value)


class NullResidualProbe(nn.Module):
    """Predict a null AR feature as h_cond + R(h_cond, absolute_position)."""

    def __init__(
        self,
        condition_dim,
        seq_len,
        hidden_dim=512,
        depth=2,
        expansion=2.0,
    ):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if depth < 0:
            raise ValueError("depth must be non-negative.")
        self.condition_dim = condition_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.expansion = expansion
        self.cond_norm = nn.RMSNorm(condition_dim, eps=1e-6)
        self.cond_proj = nn.Linear(condition_dim, hidden_dim)
        self.position_embedding = nn.Embedding(seq_len, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden_dim, expansion) for _ in range(depth)]
        )
        self.output_norm = nn.RMSNorm(hidden_dim, eps=1e-6)
        self.output = nn.Linear(hidden_dim, condition_dim)
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.xavier_uniform_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)
        nn.init.normal_(self.position_embedding.weight, std=0.02)
        for block in self.blocks:
            nn.init.xavier_uniform_(block.fc1.weight)
            nn.init.zeros_(block.fc1.bias)
            nn.init.xavier_uniform_(block.fc2.weight)
            nn.init.zeros_(block.fc2.bias)
        # The probe starts exactly at h_null_hat = h_cond.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, cond, positions):
        if cond.ndim != 2 or cond.shape[-1] != self.condition_dim:
            raise ValueError(
                f"Expected [tokens, {self.condition_dim}] conditions, "
                f"got {tuple(cond.shape)}."
            )
        positions = torch.as_tensor(positions, device=cond.device, dtype=torch.long)
        if positions.ndim != 1 or positions.shape[0] != cond.shape[0]:
            raise ValueError(
                f"Expected one absolute position per token, got {tuple(positions.shape)}."
            )
        if positions.numel() and (
            int(positions.min()) < 0 or int(positions.max()) >= self.seq_len
        ):
            raise ValueError("Probe positions are outside the raster sequence.")
        hidden = self.cond_proj(self.cond_norm(cond))
        hidden = hidden + self.position_embedding(positions).to(hidden.dtype)
        for block in self.blocks:
            hidden = block(hidden)
        residual = self.output(self.output_norm(hidden))
        return cond + residual


def feature_distance(prediction, target, cosine_weight=1.0, eps=1e-8):
    """Scale-normalized feature MSE plus cosine distance."""
    prediction = prediction.float()
    target = target.float()
    per_token_squared_error = (prediction - target).square().sum(dim=-1)
    target_energy = target.square().sum(dim=-1).mean().clamp_min(eps)
    normalized_mse = per_token_squared_error.mean() / target_energy
    cosine = F.cosine_similarity(prediction, target, dim=-1, eps=eps)
    cosine_loss = 1.0 - cosine.mean()
    loss = normalized_mse + cosine_weight * cosine_loss
    return loss, {
        "normalized_mse": normalized_mse.detach(),
        "cosine_loss": cosine_loss.detach(),
        "cosine": cosine.mean().detach(),
        "per_token_normalized_mse": (
            per_token_squared_error / target.square().sum(dim=-1).clamp_min(eps)
        ).detach(),
        "per_token_cosine": cosine.detach(),
    }
