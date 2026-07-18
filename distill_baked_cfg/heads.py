import torch
import torch.nn as nn

from SphereAR.diff_head import MlpEncoder


EXPERIMENT_A = "a"
EXPERIMENT_B = "b"
EXPERIMENTS = (EXPERIMENT_A, EXPERIMENT_B)


class ScaleEmbedding(nn.Module):
    """Embed a local CFG scale as a residual in the AR condition space."""

    def __init__(self, condition_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
        )
        nn.init.xavier_uniform_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, cfg_scale):
        return self.net(cfg_scale.float().view(-1, 1))


class ConditionFuser(nn.Module):
    """Fuse conditional/null AR states while starting exactly from h_cond."""

    def __init__(self, condition_dim):
        super().__init__()
        self.scale_embed = nn.Sequential(
            nn.Linear(1, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
        )
        self.residual = nn.Sequential(
            nn.Linear(condition_dim * 3, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
        )
        for module in (self.scale_embed[0], self.scale_embed[2], self.residual[0]):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
        nn.init.zeros_(self.residual[2].weight)
        nn.init.zeros_(self.residual[2].bias)

    def forward(self, cond, uncond, cfg_scale):
        scale = self.scale_embed(cfg_scale.float().view(-1, 1)).to(cond.dtype)
        inputs = torch.cat([cond, uncond - cond, scale], dim=-1)
        return cond + self.residual(inputs)


class BakedCFGHead(nn.Module):
    """One-call CFG student for Experiment A or B.

    Experiment A receives only the conditional AR state and the local CFG scale.
    Experiment B fuses conditional and null AR states before one large head call.
    """

    def __init__(self, teacher_head, experiment):
        super().__init__()
        experiment = experiment.lower()
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown baked-CFG experiment {experiment!r}.")
        teacher_net = teacher_head.net
        condition_dim = teacher_net.cond_embed.in_features
        self.experiment = experiment
        self.ch_target = teacher_head.ch_target
        self.condition_dim = condition_dim
        self.net = MlpEncoder(
            in_channels=teacher_net.in_channels,
            model_channels=teacher_net.model_channels,
            z_channels=condition_dim,
            num_res_blocks=teacher_net.num_res_blocks,
            num_ada_ln_blocks=len(teacher_net.ada_ln_blocks),
            grad_checkpointing=teacher_net.grad_checkpointing,
        )
        if experiment == EXPERIMENT_A:
            self.scale_embedding = ScaleEmbedding(condition_dim)
            self.condition_fuser = None
        else:
            self.scale_embedding = None
            self.condition_fuser = ConditionFuser(condition_dim)

    def initialize_base_from_oracle(self, oracle_head):
        self.net.load_state_dict(oracle_head.net.state_dict(), strict=True)

    def fused_condition(self, cond, cfg_scale, uncond=None):
        if self.experiment == EXPERIMENT_A:
            if uncond is not None:
                raise ValueError("Experiment A must not receive a null condition.")
            scale_residual = self.scale_embedding(cfg_scale).to(cond.dtype)
            return cond + scale_residual
        if uncond is None:
            raise ValueError("Experiment B requires a null condition.")
        return self.condition_fuser(cond, uncond, cfg_scale)

    def forward(self, noise, cond, cfg_scale, uncond=None):
        fused_cond = self.fused_condition(cond, cfg_scale, uncond)
        t = torch.zeros(noise.shape[0], device=noise.device, dtype=torch.float32)
        velocity = self.net(noise, t, fused_cond)
        return noise + velocity
