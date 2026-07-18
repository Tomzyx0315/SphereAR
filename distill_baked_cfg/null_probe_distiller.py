from contextlib import nullcontext

import torch

from distill_baked_cfg.distiller import BakedCFGDistiller, unwrap_model
from distill_baked_cfg.heads import EXPERIMENT_B
from distill_baked_cfg.null_probe import feature_distance


class NullProbeDistiller:
    """Stage-1 real-prefix distillation for a single-AR null residual probe."""

    def __init__(
        self,
        teacher,
        null_probe,
        baked_head,
        oracle_head=None,
        cfg_scale=4.6,
        cfg_schedule="linear",
        head_token_batch_size=4096,
        feature_cosine_weight=1.0,
    ):
        self.teacher = teacher
        self.null_probe = null_probe
        self.baked_head = baked_head
        self.oracle_head = oracle_head
        self.cfg_scale = cfg_scale
        self.cfg_schedule = cfg_schedule
        self.head_token_batch_size = head_token_batch_size
        self.feature_cosine_weight = feature_cosine_weight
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

    @property
    def device(self):
        return self.base.device

    @torch.no_grad()
    def encode_real_latents(self, images):
        return self.base.encode_real_latents(images)

    @torch.no_grad()
    def real_prefix_conditions(self, class_id, real_latents):
        return self.base.real_prefix_conditions(class_id, real_latents)

    def _selected_features(self, conditions, positions):
        if conditions.ndim != 4 or conditions.shape[0] != 2:
            raise ValueError(
                "Expected [conditional/null, batch, position, channel] features."
            )
        positions = positions.to(device=conditions.device, dtype=torch.long)
        selected = conditions[:, :, positions, :].permute(0, 2, 1, 3).contiguous()
        return selected[0], selected[1]

    def _token_layout(self, features, positions):
        num_pos, batch, condition_dim = features.shape
        flat = features.reshape(num_pos * batch, condition_dim)
        flat_positions = positions.repeat_interleave(batch)
        scales = self.base.cfg_at_positions(positions, dtype=torch.float32)
        flat_scales = scales.repeat_interleave(batch)
        return flat, flat_positions, flat_scales

    def _head_from_fused(self, noise, fused):
        if noise.shape[0] != fused.shape[0]:
            raise ValueError("Head noise and fused-condition batches must match.")
        chunk = self.head_token_batch_size
        outputs = []
        baked = self.baked_head
        for start in range(0, noise.shape[0], chunk if chunk and chunk > 0 else noise.shape[0]):
            end = (
                min(start + chunk, noise.shape[0])
                if chunk is not None and chunk > 0
                else noise.shape[0]
            )
            noise_chunk = noise[start:end]
            fused_chunk = fused[start:end]
            t = torch.zeros(
                noise_chunk.shape[0], device=noise.device, dtype=torch.float32
            )
            velocity = baked.net(noise_chunk, t, fused_chunk)
            outputs.append(noise_chunk + velocity)
        return torch.cat(outputs, dim=0)

    def paired_real_prefix(self, class_id, real_latents, positions=None, noise=None):
        if self.oracle_head is None:
            raise RuntimeError("Stage-1 training targets require the endpoint oracle.")
        conditions = self.real_prefix_conditions(class_id, real_latents)
        if positions is None:
            positions = torch.arange(self.seq_len, device=class_id.device)
        else:
            positions = positions.to(device=class_id.device, dtype=torch.long)
        cond, target_uncond = self._selected_features(conditions, positions)
        num_pos, batch, condition_dim = cond.shape
        if noise is None:
            noise = torch.randn(
                num_pos,
                batch,
                self.teacher.latent_dim,
                device=class_id.device,
            )
        if noise.shape != (num_pos, batch, self.teacher.latent_dim):
            raise ValueError("Stage-1 shared noise has an unexpected shape.")

        with torch.no_grad():
            target_token, _, _, _ = self.base.oracle_targets(
                conditions, noise, positions
            )
        cond_flat, flat_positions, flat_scales = self._token_layout(cond, positions)
        target_uncond_flat = target_uncond.reshape(num_pos * batch, condition_dim)
        baked = self.baked_head
        with torch.no_grad():
            target_fused_flat = baked.fused_condition(
                cond_flat, flat_scales, target_uncond_flat
            )

        predicted_uncond_flat = self.null_probe(cond_flat, flat_positions)
        predicted_fused_flat = baked.fused_condition(
            cond_flat, flat_scales, predicted_uncond_flat
        )
        raw = self._head_from_fused(
            noise.reshape(num_pos * batch, -1), predicted_fused_flat
        )
        prediction = self.teacher.vae.normalize(
            raw.view(num_pos, batch, self.teacher.latent_dim)
        )
        return prediction, target_token, {
            "positions": positions,
            "cond": cond,
            "predicted_uncond": predicted_uncond_flat.view(
                num_pos, batch, condition_dim
            ),
            "target_uncond": target_uncond,
            "predicted_fused": predicted_fused_flat.view(
                num_pos, batch, condition_dim
            ),
            "target_fused": target_fused_flat.view(num_pos, batch, condition_dim),
        }

    def loss(
        self,
        prediction,
        target_token,
        diagnostics,
        token_weight=1.0,
        fused_weight=1.0,
        uncond_weight=0.25,
    ):
        latent_dim = prediction.shape[-1]
        token_cosine = (
            prediction.float() * target_token.float()
        ).sum(dim=-1) / latent_dim
        token_loss = 1.0 - token_cosine.mean()
        uncond_loss, uncond_logs = feature_distance(
            diagnostics["predicted_uncond"],
            diagnostics["target_uncond"],
            self.feature_cosine_weight,
        )
        fused_loss, fused_logs = feature_distance(
            diagnostics["predicted_fused"],
            diagnostics["target_fused"],
            self.feature_cosine_weight,
        )
        total = (
            token_weight * token_loss
            + fused_weight * fused_loss
            + uncond_weight * uncond_loss
        )
        logs = {
            "loss": total.detach(),
            "token_loss": token_loss.detach(),
            "token_cosine": token_cosine.mean().detach(),
            "uncond_loss": uncond_loss.detach(),
            "uncond_cosine": uncond_logs["cosine"],
            "uncond_normalized_mse": uncond_logs["normalized_mse"],
            "fused_loss": fused_loss.detach(),
            "fused_cosine": fused_logs["cosine"],
            "fused_normalized_mse": fused_logs["normalized_mse"],
            "token_cosine_by_position": token_cosine.mean(dim=1).detach(),
            "uncond_cosine_by_position": uncond_logs["per_token_cosine"]
            .mean(dim=1)
            .detach(),
            "fused_cosine_by_position": fused_logs["per_token_cosine"]
            .mean(dim=1)
            .detach(),
        }
        positions = diagnostics["positions"]
        third = max(1, self.seq_len // 3)
        for region, mask in {
            "early": positions < third,
            "middle": (positions >= third) & (positions < 2 * third),
            "late": positions >= 2 * third,
        }.items():
            if mask.any():
                logs[f"{region}_token_cosine"] = token_cosine[mask].mean().detach()
                logs[f"{region}_uncond_cosine"] = uncond_logs[
                    "per_token_cosine"
                ][mask].mean().detach()
                logs[f"{region}_fused_cosine"] = fused_logs[
                    "per_token_cosine"
                ][mask].mean().detach()
        return total, logs

    def _run_ar_step(self, ar_input, start_pos, end_pos):
        with torch.no_grad():
            return self.teacher.forward_model(ar_input, start_pos, end_pos)

    @torch.no_grad()
    def generate_latents_autoregressive(self, class_id):
        """One conditional AR/KV stream plus one frozen Experiment-B head call."""
        teacher = self.teacher
        batch = class_id.shape[0]
        teacher.enable_kv_cache(batch)
        class_tokens = teacher.cls_embedding(class_id).view(
            batch, teacher.cls_token_num, -1
        )
        probe = unwrap_model(self.null_probe)
        baked = self.baked_head
        latents = []
        last_pred = None
        for pos in range(self.seq_len):
            if pos == 0:
                x = self._run_ar_step(class_tokens, 0, teacher.cls_token_num)
            else:
                x = self._run_ar_step(
                    teacher.proj_in(last_pred),
                    pos + teacher.cls_token_num - 1,
                    pos + teacher.cls_token_num,
                )
            cond = x[:, -1, :] + teacher.pos_for_diff.weight[pos]
            positions = torch.full((batch,), pos, device=class_id.device)
            predicted_uncond = probe(cond, positions)
            scale = self.base.cfg_at_positions(
                torch.tensor([pos], device=class_id.device), dtype=torch.float32
            ).expand(batch)
            noise = torch.randn(batch, teacher.latent_dim, device=class_id.device)
            raw = baked(noise, cond, scale, predicted_uncond)
            pred = teacher.vae.normalize(raw.view(batch, 1, -1))
            latents.append(pred)
            last_pred = pred
        return torch.cat(latents, dim=1)

    def decode_latents(self, latents):
        return self.teacher.vae.decode(latents)
