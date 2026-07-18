import torch

from distill_baked_cfg.distiller import BakedCFGDistiller, unwrap_model
from distill_baked_cfg.heads import EXPERIMENT_B
from distill_baked_cfg.null_probe import feature_distance


class SingleARStage2Distiller:
    """Stage-2 real-prefix distillation for one adapted AR and dual readouts."""

    def __init__(
        self,
        teacher,
        student,
        baked_head,
        oracle_head=None,
        cfg_scale=4.6,
        cfg_schedule="linear",
        head_token_batch_size=4096,
        feature_cosine_weight=1.0,
        ar_checkpointing=True,
    ):
        self.teacher = teacher
        self.student = student
        self.baked_head = baked_head
        self.oracle_head = oracle_head
        self.feature_cosine_weight = feature_cosine_weight
        self.ar_checkpointing = ar_checkpointing
        self.base = BakedCFGDistiller(
            teacher=teacher,
            student_head=baked_head,
            oracle_head=oracle_head,
            experiment=EXPERIMENT_B,
            cfg_scale=cfg_scale,
            cfg_schedule=cfg_schedule,
            head_token_batch_size=head_token_batch_size,
        )

    @property
    def seq_len(self):
        return self.base.seq_len

    @torch.no_grad()
    def encode_real_latents(self, images):
        return self.base.encode_real_latents(images)

    def _head_from_fused(self, noise, fused):
        if noise.shape[0] != fused.shape[0]:
            raise ValueError("Head noise and fused-condition batches must match.")
        chunk = self.base.head_token_batch_size
        if chunk is None or chunk <= 0:
            chunk = noise.shape[0]
        outputs = []
        for start in range(0, noise.shape[0], chunk):
            end = min(start + chunk, noise.shape[0])
            noise_chunk = noise[start:end]
            timestep = torch.zeros(
                noise_chunk.shape[0], device=noise.device, dtype=torch.float32
            )
            velocity = self.baked_head.net(
                noise_chunk, timestep, fused[start:end]
            )
            outputs.append(noise_chunk + velocity)
        return torch.cat(outputs, dim=0)

    def paired_real_prefix(self, class_id, real_latents, positions=None, noise=None):
        if self.oracle_head is None:
            raise RuntimeError("Stage-2 training targets require the endpoint oracle.")
        if positions is None:
            positions = torch.arange(self.seq_len, device=class_id.device)
        else:
            positions = positions.to(device=class_id.device, dtype=torch.long)
        if positions.ndim != 1 or positions.numel() == 0:
            raise ValueError("Stage-2 positions must be a non-empty 1D tensor.")

        with torch.no_grad():
            teacher_conditions = self.base.real_prefix_conditions(class_id, real_latents)
        selected_teacher = teacher_conditions[:, :, positions, :].permute(
            0, 2, 1, 3
        ).contiguous()
        target_cond, target_uncond = selected_teacher[0], selected_teacher[1]
        num_pos, batch, condition_dim = target_cond.shape
        if noise is None:
            noise = torch.randn(
                num_pos, batch, self.teacher.latent_dim, device=class_id.device
            )
        if noise.shape != (num_pos, batch, self.teacher.latent_dim):
            raise ValueError("Stage-2 shared noise has an unexpected shape.")

        with torch.no_grad():
            target_token, _, _, _ = self.base.oracle_targets(
                teacher_conditions, noise, positions
            )
            scales = self.base.cfg_at_positions(positions, dtype=torch.float32)
            flat_scales = scales.repeat_interleave(batch)
            target_fused = self.baked_head.fused_condition(
                target_cond.reshape(num_pos * batch, condition_dim),
                flat_scales,
                target_uncond.reshape(num_pos * batch, condition_dim),
            ).view(num_pos, batch, condition_dim)

        _, predicted_cond, predicted_uncond = self.student(
            self.teacher,
            class_id,
            real_latents,
            positions,
            self.ar_checkpointing,
        )
        predicted_fused_flat = self.baked_head.fused_condition(
            predicted_cond.reshape(num_pos * batch, condition_dim),
            flat_scales,
            predicted_uncond.reshape(num_pos * batch, condition_dim),
        )
        raw = self._head_from_fused(
            noise.reshape(num_pos * batch, -1), predicted_fused_flat
        )
        prediction = self.teacher.vae.normalize(
            raw.view(num_pos, batch, self.teacher.latent_dim)
        )
        return prediction, target_token, {
            "positions": positions,
            "predicted_cond": predicted_cond,
            "target_cond": target_cond,
            "predicted_uncond": predicted_uncond,
            "target_uncond": target_uncond,
            "predicted_fused": predicted_fused_flat.view(
                num_pos, batch, condition_dim
            ),
            "target_fused": target_fused,
        }

    def loss(
        self,
        prediction,
        target_token,
        diagnostics,
        token_weight=1.0,
        fused_weight=1.0,
        cond_weight=0.1,
        uncond_weight=0.1,
    ):
        latent_dim = prediction.shape[-1]
        token_cosine = (
            prediction.float() * target_token.float()
        ).sum(dim=-1) / latent_dim
        token_loss = 1.0 - token_cosine.mean()
        feature_logs = {}
        losses = {}
        for name in ("cond", "uncond", "fused"):
            losses[name], feature_logs[name] = feature_distance(
                diagnostics[f"predicted_{name}"],
                diagnostics[f"target_{name}"],
                self.feature_cosine_weight,
            )
        total = (
            token_weight * token_loss
            + fused_weight * losses["fused"]
            + cond_weight * losses["cond"]
            + uncond_weight * losses["uncond"]
        )
        logs = {
            "loss": total.detach(),
            "token_loss": token_loss.detach(),
            "token_cosine": token_cosine.mean().detach(),
            "token_cosine_by_position": token_cosine.mean(dim=1).detach(),
        }
        for name in ("cond", "uncond", "fused"):
            logs[f"{name}_loss"] = losses[name].detach()
            logs[f"{name}_cosine"] = feature_logs[name]["cosine"]
            logs[f"{name}_normalized_mse"] = feature_logs[name]["normalized_mse"]
            logs[f"{name}_cosine_by_position"] = feature_logs[name][
                "per_token_cosine"
            ].mean(dim=1).detach()
        positions = diagnostics["positions"]
        third = max(1, self.seq_len // 3)
        masks = {
            "early": positions < third,
            "middle": (positions >= third) & (positions < 2 * third),
            "late": positions >= 2 * third,
        }
        for region, mask in masks.items():
            if not mask.any():
                continue
            logs[f"{region}_token_cosine"] = token_cosine[mask].mean().detach()
            for name in ("cond", "uncond", "fused"):
                per_position = feature_logs[name]["per_token_cosine"].mean(dim=1)
                logs[f"{region}_{name}_cosine"] = per_position[mask].mean().detach()
        return total, logs

    @torch.no_grad()
    def generate_latents_autoregressive(self, class_id):
        """Deploy one adapted AR/KV stream and one Experiment-B head call."""
        teacher = self.teacher
        student = unwrap_model(self.student)
        batch = class_id.shape[0]
        teacher.enable_kv_cache(batch)
        class_tokens = student.fused_class_tokens(teacher, class_id)
        latents = []
        last_prediction = None
        for position in range(self.seq_len):
            if position == 0:
                hidden = student.forward_onestep(
                    teacher, class_tokens, 0, teacher.cls_token_num
                )
            else:
                hidden = student.forward_onestep(
                    teacher,
                    teacher.proj_in(last_prediction),
                    position + teacher.cls_token_num - 1,
                    position + teacher.cls_token_num,
                )
            shared = hidden[:, -1, :] + teacher.pos_for_diff.weight[position]
            positions = torch.full(
                (batch,), position, device=class_id.device, dtype=torch.long
            )
            predicted_cond = student.conditional_readout(shared, positions)
            predicted_uncond = student.null_readout(shared, positions)
            scale = self.base.cfg_at_positions(
                torch.tensor([position], device=class_id.device), dtype=torch.float32
            ).expand(batch)
            noise = torch.randn(batch, teacher.latent_dim, device=class_id.device)
            raw = self.baked_head(noise, predicted_cond, scale, predicted_uncond)
            prediction = teacher.vae.normalize(raw.view(batch, 1, -1))
            latents.append(prediction)
            last_prediction = prediction
        return torch.cat(latents, dim=1)

    def decode_latents(self, latents):
        return self.teacher.vae.decode(latents)
