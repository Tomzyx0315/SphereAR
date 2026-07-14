import torch
import torch.nn as nn

from SphereAR.diff_head import MlpEncoder


class CfgAdapter(nn.Module):
    """Zero-initialized adapter that injects CFG scale into AR conditioning."""

    def __init__(self, cond_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, cond_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, cond, cfg_scale):
        if not torch.is_tensor(cfg_scale):
            cfg_scale = torch.full(
                (cond.shape[0],),
                float(cfg_scale),
                device=cond.device,
                dtype=torch.float32,
            )
        cfg_scale = cfg_scale.to(device=cond.device, dtype=torch.float32).reshape(-1, 1)
        if cfg_scale.shape[0] == 1 and cond.shape[0] != 1:
            cfg_scale = cfg_scale.expand(cond.shape[0], 1)
        if cfg_scale.shape[0] != cond.shape[0]:
            raise ValueError(
                f"cfg_scale batch {cfg_scale.shape[0]} does not match cond batch {cond.shape[0]}."
            )
        cfg_delta = cfg_scale - 1.0
        return cond + self.net(cfg_delta).to(dtype=cond.dtype)


class OneStepHead(nn.Module):
    """One-step latent generator initialized from a trained SphereAR diffusion head."""

    def __init__(self, teacher_head):
        super().__init__()
        teacher_net = teacher_head.net
        self.ch_target = teacher_head.ch_target
        cond_dim = teacher_net.cond_embed.in_features
        self.net = MlpEncoder(
            in_channels=teacher_net.in_channels,
            model_channels=teacher_net.model_channels,
            z_channels=cond_dim,
            num_res_blocks=teacher_net.num_res_blocks,
            num_ada_ln_blocks=len(teacher_net.ada_ln_blocks),
            grad_checkpointing=teacher_net.grad_checkpointing,
        )
        self.net.load_state_dict(teacher_net.state_dict(), strict=True)
        self.cfg_adapter = CfgAdapter(cond_dim, teacher_net.model_channels)

    def forward(self, noise, cond, cfg_scale=None):
        if cfg_scale is not None:
            cond = self.cfg_adapter(cond, cfg_scale)
        t = torch.zeros(noise.shape[0], device=noise.device, dtype=torch.float32)
        velocity = self.net(noise, t, cond)
        return noise + velocity


class FakeScoreHead(nn.Module):
    """Trainable fake score model used by the distribution matching loss."""

    def __init__(self, teacher_head):
        super().__init__()
        teacher_net = teacher_head.net
        self.ch_target = teacher_head.ch_target
        self.net = MlpEncoder(
            in_channels=teacher_net.in_channels,
            model_channels=teacher_net.model_channels,
            z_channels=teacher_net.cond_embed.in_features,
            num_res_blocks=teacher_net.num_res_blocks,
            num_ada_ln_blocks=len(teacher_net.ada_ln_blocks),
            grad_checkpointing=teacher_net.grad_checkpointing,
        )
        self.net.load_state_dict(teacher_net.state_dict(), strict=True)

    def forward(self, x, t, cond):
        return self.net(x, t, cond)


def load_one_step_head_state_dict(head, state_dict, source="checkpoint"):
    missing, unexpected = head.load_state_dict(state_dict, strict=False)
    allowed_missing = [key for key in missing if key.startswith("cfg_adapter.")]
    bad_missing = [key for key in missing if key not in allowed_missing]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Could not load student_head from {source}; "
            f"missing={bad_missing}, unexpected={unexpected}"
        )
    return missing, unexpected
