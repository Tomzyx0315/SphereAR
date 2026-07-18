import torch

from .heads import EXPERIMENT_A, EXPERIMENT_B


BAKED_CFG_MODE = "paired_endpoint_baked_cfg_v1"
ORACLE_DISTILL_MODE = "cond_uncond_separate"
ORACLE_NORMALIZATION_ORDER = "normalize_branches_then_cfg_then_normalize"


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


class BakedCFGDistiller:
    """Distill a frozen two-branch endpoint-CFG oracle into one head call."""

    def __init__(
        self,
        teacher,
        student_head,
        oracle_head=None,
        experiment=EXPERIMENT_A,
        cfg_scale=4.6,
        cfg_schedule="linear",
        head_token_batch_size=16384,
    ):
        experiment = experiment.lower()
        if experiment not in (EXPERIMENT_A, EXPERIMENT_B):
            raise ValueError(f"Unknown baked-CFG experiment {experiment!r}.")
        if cfg_scale <= 1.0:
            raise ValueError("Baked-CFG distillation requires cfg_scale > 1.")
        if cfg_schedule not in ("linear", "constant"):
            raise ValueError(f"Unknown CFG schedule {cfg_schedule!r}.")
        self.teacher = teacher
        self.student_head = student_head
        self.oracle_head = oracle_head
        self.experiment = experiment
        self.cfg_scale = cfg_scale
        self.cfg_schedule = cfg_schedule
        self.head_token_batch_size = head_token_batch_size

    @property
    def seq_len(self):
        return self.teacher.h * self.teacher.w

    def cfg_at_positions(self, positions, dtype=torch.float32):
        positions = torch.as_tensor(positions, device=self.device)
        if self.cfg_schedule == "constant":
            values = torch.full(
                positions.shape,
                self.cfg_scale,
                device=positions.device,
                dtype=torch.float64,
            )
        else:
            values = (
                1.0
                + (self.cfg_scale - 1.0)
                * positions.to(torch.float64)
                / self.seq_len
            )
        return values.to(dtype=dtype)

    @property
    def device(self):
        return next(self.teacher.parameters()).device

    def _head_forward(self, head, noise, cond, cfg_scale=None, uncond=None):
        if noise.shape[0] != cond.shape[0]:
            raise ValueError("Noise and conditional batches must match.")
        if uncond is not None and uncond.shape[0] != noise.shape[0]:
            raise ValueError("Noise and null-condition batches must match.")
        if cfg_scale is not None and cfg_scale.shape[0] != noise.shape[0]:
            raise ValueError("Noise and CFG-scale batches must match.")
        chunk = self.head_token_batch_size
        if chunk is None or chunk <= 0 or noise.shape[0] <= chunk:
            if cfg_scale is None:
                return head(noise, cond)
            return head(noise, cond, cfg_scale, uncond)
        outputs = []
        for start in range(0, noise.shape[0], chunk):
            end = min(start + chunk, noise.shape[0])
            if cfg_scale is None:
                outputs.append(head(noise[start:end], cond[start:end]))
            else:
                uncond_chunk = None if uncond is None else uncond[start:end]
                outputs.append(
                    head(
                        noise[start:end],
                        cond[start:end],
                        cfg_scale[start:end],
                        uncond_chunk,
                    )
                )
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def encode_real_latents(self, images):
        latents, _ = self.teacher.vae.encode(images)
        return latents

    @torch.no_grad()
    def real_prefix_conditions(self, class_id, real_latents):
        """Return [branch=2, batch, position, channel] conditions."""
        teacher = self.teacher
        null_id = torch.full_like(class_id, teacher.num_classes)
        class_for_ar = torch.cat([class_id, null_id], dim=0)
        prefix_latents = torch.cat([real_latents, real_latents], dim=0)
        branch_batch = class_for_ar.shape[0]
        class_tokens = teacher.cls_embedding(class_for_ar).view(
            branch_batch, teacher.cls_token_num, -1
        )
        prefix_tokens = teacher.proj_in(prefix_latents[:, :-1, :])
        x = torch.cat([class_tokens, prefix_tokens], dim=1)
        x = teacher.emb_norm(x)
        for layer in teacher.layers:
            x = layer(x, teacher.freqs_cis)
        x = teacher.norm(x[:, -self.seq_len :, :])
        x = x + teacher.pos_for_diff.weight
        batch = class_id.shape[0]
        return x.view(2, batch, self.seq_len, -1)

    def _selected_condition_layout(self, conditions, positions):
        if conditions.ndim != 4 or conditions.shape[0] != 2:
            raise ValueError(
                "Expected conditions with layout [2, batch, position, channel], "
                f"got {tuple(conditions.shape)}."
            )
        selected = conditions[:, :, positions, :]
        return selected.permute(0, 2, 1, 3).contiguous()

    @torch.no_grad()
    def oracle_targets(self, conditions, noise, positions):
        """Query the FID-1.95 oracle with shared noise and exact endpoint CFG."""
        if self.oracle_head is None:
            raise RuntimeError("Oracle targets require a frozen oracle head.")
        positions = positions.to(device=conditions.device, dtype=torch.long)
        selected = self._selected_condition_layout(conditions, positions)
        _, num_pos, batch, condition_dim = selected.shape
        if noise.shape != (num_pos, batch, self.teacher.latent_dim):
            raise ValueError(
                f"Noise shape {tuple(noise.shape)} does not match "
                f"({num_pos}, {batch}, {self.teacher.latent_dim})."
            )
        cond_flat = selected.reshape(2 * num_pos * batch, condition_dim)
        shared_noise = noise.reshape(num_pos * batch, -1)
        oracle_noise = torch.cat([shared_noise, shared_noise], dim=0)
        if not torch.equal(
            oracle_noise[: num_pos * batch], oracle_noise[num_pos * batch :]
        ):
            raise AssertionError("Oracle conditional/null branches must share noise.")
        raw = self._head_forward(self.oracle_head, oracle_noise, cond_flat)
        branches = raw.view(2, num_pos, batch, -1)
        branches = self.teacher.vae.normalize(branches)
        cond, uncond = branches[0], branches[1]
        scales = self.cfg_at_positions(positions, dtype=branches.dtype).view(
            num_pos, 1, 1
        )
        guided_raw = uncond + scales * (cond - uncond)
        target = self.teacher.vae.normalize(guided_raw)
        return target, cond, uncond, guided_raw

    def student_predictions(self, conditions, noise, positions):
        positions = positions.to(device=conditions.device, dtype=torch.long)
        selected = self._selected_condition_layout(conditions, positions)
        _, num_pos, batch, condition_dim = selected.shape
        cond = selected[0].reshape(num_pos * batch, condition_dim)
        uncond = None
        if self.experiment == EXPERIMENT_B:
            uncond = selected[1].reshape(num_pos * batch, condition_dim)
        noise_flat = noise.reshape(num_pos * batch, -1)
        scales = self.cfg_at_positions(positions, dtype=torch.float32)
        scales = scales.repeat_interleave(batch)
        raw = self._head_forward(
            self.student_head, noise_flat, cond, scales, uncond
        )
        raw = raw.view(num_pos, batch, -1)
        return self.teacher.vae.normalize(raw), raw

    def paired_real_prefix(self, class_id, real_latents, positions=None, noise=None):
        conditions = self.real_prefix_conditions(class_id, real_latents)
        if positions is None:
            positions = torch.arange(self.seq_len, device=class_id.device)
        else:
            positions = positions.to(device=class_id.device, dtype=torch.long)
        if noise is None:
            noise = torch.randn(
                positions.numel(),
                class_id.shape[0],
                self.teacher.latent_dim,
                device=class_id.device,
            )
        target, oracle_cond, oracle_uncond, oracle_guided_raw = self.oracle_targets(
            conditions, noise, positions
        )
        prediction, student_raw = self.student_predictions(
            conditions, noise, positions
        )
        return prediction, target, {
            "positions": positions,
            "conditions": conditions,
            "noise": noise,
            "student_raw": student_raw,
            "oracle_cond": oracle_cond,
            "oracle_uncond": oracle_uncond,
            "oracle_guided_raw": oracle_guided_raw,
        }

    def paired_loss(self, prediction, target, diagnostics=None):
        latent_dim = prediction.shape[-1]
        cosine = (prediction.float() * target.float()).sum(dim=-1) / latent_dim
        loss = 1.0 - cosine.mean()
        logs = {
            "paired_loss": loss.detach(),
            "paired_cosine": cosine.mean().detach(),
            "paired_chordal": (
                (prediction.float() - target.float()).pow(2).sum(dim=-1)
                / (2 * latent_dim)
            )
            .mean()
            .detach(),
            "student_norm": prediction.float().norm(dim=-1).mean().detach(),
            "target_norm": target.float().norm(dim=-1).mean().detach(),
            "cosine_by_position": cosine.mean(dim=1).detach(),
        }
        if diagnostics is not None:
            student_raw = diagnostics["student_raw"].float()
            oracle_cond = diagnostics["oracle_cond"].float()
            oracle_uncond = diagnostics["oracle_uncond"].float()
            target_float = target.float()
            logs.update(
                {
                    "student_raw_norm": student_raw.norm(dim=-1).mean().detach(),
                    "oracle_branch_cosine": (
                        (oracle_cond * oracle_uncond).sum(dim=-1) / latent_dim
                    ).mean().detach(),
                    "oracle_cfg_correction": (
                        target_float - oracle_cond
                    ).norm(dim=-1).mean().detach(),
                }
            )
            positions = diagnostics["positions"]
            third = max(1, self.seq_len // 3)
            regions = {
                "early_cosine": positions < third,
                "middle_cosine": (positions >= third) & (positions < 2 * third),
                "late_cosine": positions >= 2 * third,
            }
            for name, mask in regions.items():
                if mask.any():
                    logs[name] = cosine[mask].mean().detach()
        return loss, logs

    def _run_ar_step(self, ar_input, start_pos, end_pos):
        with torch.no_grad():
            return self.teacher.forward_model(ar_input, start_pos, end_pos)

    @torch.no_grad()
    def generate_latents_autoregressive(self, class_id):
        """Deploy A with one AR branch, or B with two AR branches and one head call."""
        teacher = self.teacher
        batch = class_id.shape[0]
        if self.experiment == EXPERIMENT_A:
            class_for_ar = class_id
        else:
            null_id = torch.full_like(class_id, teacher.num_classes)
            class_for_ar = torch.cat([class_id, null_id], dim=0)
        teacher.enable_kv_cache(class_for_ar.shape[0])
        class_tokens = teacher.cls_embedding(class_for_ar).view(
            class_for_ar.shape[0], teacher.cls_token_num, -1
        )
        latents = []
        last_pred = None
        student = unwrap_model(self.student_head)
        for pos in range(self.seq_len):
            if pos == 0:
                x = self._run_ar_step(class_tokens, 0, teacher.cls_token_num)
            else:
                x = self._run_ar_step(
                    teacher.proj_in(last_pred),
                    pos + teacher.cls_token_num - 1,
                    pos + teacher.cls_token_num,
                )
            condition = x[:, -1, :] + teacher.pos_for_diff.weight[pos]
            cond = condition[:batch]
            uncond = condition[batch:] if self.experiment == EXPERIMENT_B else None
            noise = torch.randn(batch, teacher.latent_dim, device=class_id.device)
            scale = self.cfg_at_positions(
                torch.tensor([pos], device=class_id.device), dtype=torch.float32
            ).expand(batch)
            raw = student(noise, cond, scale, uncond)
            pred = teacher.vae.normalize(raw.view(batch, 1, -1))
            latents.append(pred)
            last_pred = (
                pred
                if self.experiment == EXPERIMENT_A
                else torch.cat([pred, pred], dim=0)
            )
        return torch.cat(latents, dim=1)

    def decode_latents(self, latents):
        return self.teacher.vae.decode(latents)
