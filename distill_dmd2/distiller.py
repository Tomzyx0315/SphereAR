from contextlib import nullcontext

import torch
import torch.nn.functional as F

DISTILL_MODE = "cond_uncond_separate"


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


class SphereARDMD2Distiller:
    """Wraps a frozen SphereAR teacher with one-step student and fake score heads."""

    def __init__(
        self,
        teacher,
        student_head,
        fake_score_head,
        discriminator,
        cfg_scale=1.0,
        cfg_schedule="linear",
        gan_loss_type="hinge",
        dm_eps=1e-6,
        head_token_batch_size=16384,
    ):
        self.teacher = teacher
        self.student_head = student_head
        self.fake_score_head = fake_score_head
        self.discriminator = discriminator
        self.cfg_scale = cfg_scale
        self.cfg_schedule = cfg_schedule
        self.gan_loss_type = gan_loss_type
        self.dm_eps = dm_eps
        self.head_token_batch_size = head_token_batch_size

    @property
    def device(self):
        return next(self.teacher.parameters()).device

    @property
    def branch_mult(self):
        """Conditional and null branches are always distilled separately."""
        return 2

    def _cfg_at_pos(self, pos):
        if self.cfg_scale <= 1.0:
            return 1.0
        if self.cfg_schedule == "constant":
            return self.cfg_scale
        if self.cfg_schedule == "linear":
            seq_len = self.teacher.h * self.teacher.w
            return 1.0 + (self.cfg_scale - 1.0) * pos / seq_len
        raise ValueError(f"Unknown cfg schedule: {self.cfg_schedule}")

    def _combine_cfg(self, tensor, pos):
        cond, uncond = torch.chunk(tensor, 2, dim=0)
        cfg = self._cfg_at_pos(pos)
        if cfg == 1.0:
            return cond
        return uncond + cfg * (cond - uncond)

    def _flatten_conditions(self, conds, bsz, num_pos):
        """Flatten [CFG branch, batch, position, channel] in branch-major order."""
        expected_bsz = self.branch_mult * bsz
        if conds.shape[0] != expected_bsz or conds.shape[1] != num_pos:
            raise ValueError(
                "Condition shape does not match CFG/batch/position layout: "
                f"got {tuple(conds.shape)}, expected "
                f"({expected_bsz}, {num_pos}, channels)."
            )
        conds = conds.reshape(self.branch_mult, bsz, num_pos, -1)
        return conds.permute(0, 2, 1, 3).reshape(
            self.branch_mult * num_pos * bsz, -1
        )

    def _head_forward(self, head, x, t, cond):
        """Run a token-wise head in large chunks to avoid oversized forwards."""
        if x.shape[0] != cond.shape[0]:
            raise ValueError(
                f"Head input and condition batches differ: {x.shape[0]} != {cond.shape[0]}."
            )
        if t is not None and t.shape[0] != x.shape[0]:
            raise ValueError(
                f"Head input and timestep batches differ: {x.shape[0]} != {t.shape[0]}."
            )
        chunk_size = self.head_token_batch_size
        if chunk_size is None or chunk_size <= 0 or x.shape[0] <= chunk_size:
            return head(x, cond) if t is None else head(x, t, cond)
        outputs = []
        for start in range(0, x.shape[0], chunk_size):
            end = min(start + chunk_size, x.shape[0])
            if t is None:
                outputs.append(head(x[start:end], cond[start:end]))
            else:
                outputs.append(head(x[start:end], t[start:end], cond[start:end]))
        return torch.cat(outputs, dim=0)

    def _student_branches(self, noise, cond):
        student_head = (
            self.student_head if torch.is_grad_enabled() else unwrap_model(self.student_head)
        )
        noise_for_head = torch.cat([noise, noise], dim=0)
        pred = student_head(noise_for_head, cond)
        return self.teacher.vae.normalize(pred)

    def _guided_student_step(self, noise, cond, pos):
        if self.cfg_scale <= 1.0:
            student_head = (
                self.student_head
                if torch.is_grad_enabled()
                else unwrap_model(self.student_head)
            )
            pred = student_head(noise, cond)
            return self.teacher.vae.normalize(pred.view(pred.shape[0], 1, -1))
        pred = self._student_branches(noise, cond)
        pred = self._combine_cfg(pred, pos)
        return self.teacher.vae.normalize(pred.view(pred.shape[0], 1, -1))

    def _run_ar_step(self, ar_input, start_pos, end_pos, requires_grad=False):
        if requires_grad:
            return self.teacher.forward_model_uncompiled(ar_input, start_pos, end_pos)
        with torch.no_grad():
            return self.teacher.forward_model(ar_input, start_pos, end_pos)

    @torch.no_grad()
    def encode_real_latents(self, images):
        latents, _ = self.teacher.vae.encode(images)
        return latents

    @torch.no_grad()
    def real_prefix_conditions(self, class_id, real_latents):
        teacher = self.teacher
        cond_null = torch.ones_like(class_id) * teacher.num_classes
        class_for_ar = torch.cat([class_id, cond_null], dim=0)
        prefix_latents = torch.cat([real_latents, real_latents], dim=0)

        bsz = class_for_ar.shape[0]
        class_tokens = teacher.cls_embedding(class_for_ar).view(
            bsz, teacher.cls_token_num, -1
        )
        prefix_tokens = teacher.proj_in(prefix_latents[:, :-1, :])
        x = torch.cat([class_tokens, prefix_tokens], dim=1)

        x = teacher.emb_norm(x)
        for layer in teacher.layers:
            x = layer(x, teacher.freqs_cis)
        x = x[:, -teacher.h * teacher.w :, :]
        x = teacher.norm(x)
        return x + teacher.pos_for_diff.weight

    def _generate_from_conditions(self, class_id, conds, requires_grad):
        bsz = class_id.shape[0]
        seq_len = self.teacher.h * self.teacher.w
        cond_flat = self._flatten_conditions(conds, bsz, seq_len)
        head_context = nullcontext() if requires_grad else torch.no_grad()
        with head_context:
            # Real-prefix conditions are already known for every raster position,
            # so all student tokens can be evaluated as one large token batch.
            noise = torch.randn(
                seq_len,
                bsz,
                self.teacher.latent_dim,
                device=class_id.device,
            ).reshape(seq_len * bsz, self.teacher.latent_dim)
            noise_for_head = torch.cat([noise, noise], dim=0)
            student_head = (
                self.student_head
                if torch.is_grad_enabled()
                else unwrap_model(self.student_head)
            )
            pred = self._head_forward(student_head, noise_for_head, None, cond_flat)
            pred = pred.view(self.branch_mult, seq_len, bsz, -1)
            pred = pred.permute(0, 2, 1, 3).contiguous()
            return self.teacher.vae.normalize(pred)

    def generate_latents(
        self,
        class_id,
        real_latents,
        requires_grad,
    ):
        if real_latents is None:
            raise ValueError("real prefix mode requires real_latents.")
        conds = self.real_prefix_conditions(class_id, real_latents)
        latents = self._generate_from_conditions(class_id, conds, requires_grad)
        return latents, conds

    def generate_latents_autoregressive(self, class_id, requires_grad=False):
        """Generate a full latent grid by feeding student tokens back to the AR trunk."""
        teacher = self.teacher
        use_cfg = self.cfg_scale > 1.0
        if use_cfg:
            cond_null = torch.ones_like(class_id) * teacher.num_classes
            class_for_ar = torch.cat([class_id, cond_null], dim=0)
        else:
            class_for_ar = class_id

        bsz = class_for_ar.shape[0]
        act_bsz = class_id.shape[0]
        teacher.enable_kv_cache(bsz)
        class_tokens = teacher.cls_embedding(class_for_ar).view(
            bsz, teacher.cls_token_num, -1
        )

        latents = []
        conds = []
        last_pred = None
        grad_context = nullcontext() if requires_grad else torch.no_grad()
        with grad_context:
            for pos in range(teacher.h * teacher.w):
                if pos == 0:
                    x = self._run_ar_step(
                        class_tokens,
                        0,
                        teacher.cls_token_num,
                        requires_grad=requires_grad,
                    )
                else:
                    ar_token = teacher.proj_in(last_pred)
                    x = self._run_ar_step(
                        ar_token,
                        pos + teacher.cls_token_num - 1,
                        pos + teacher.cls_token_num,
                        requires_grad=requires_grad,
                    )
                cond = x[:, -1:, :] + teacher.pos_for_diff.weight[pos : pos + 1, :]
                cond_flat = cond.view(-1, cond.shape[-1])
                conds.append(cond_flat)

                noise = torch.randn(act_bsz, teacher.latent_dim, device=class_id.device)
                pred = self._guided_student_step(noise, cond_flat, pos)
                latents.append(pred)
                last_pred = torch.cat([pred, pred], dim=0) if use_cfg else pred

        return torch.cat(latents, dim=1), torch.stack(conds, dim=1)

    def decode_latents(self, latents):
        return self.teacher.vae.decode(latents)

    def _score_x0_predictions(self, score_head, x_t, t, cond):
        velocity = self._head_forward(score_head, x_t, t, cond)
        return x_t + (1.0 - t.view(-1, 1)) * velocity

    def _select_positions(self, generated_latents, conds, position_indices):
        if position_indices is None:
            seq_len = generated_latents.shape[2]
            positions = torch.arange(seq_len, device=generated_latents.device)
            return generated_latents, conds, positions
        positions = position_indices.to(generated_latents.device)
        return generated_latents[:, :, positions, :], conds[:, positions, :], positions

    def distribution_matching_loss(self, generated_latents, conds, position_indices=None):
        generated_latents, conds, positions = self._select_positions(
            generated_latents, conds, position_indices
        )
        branches, bsz, num_pos, latent_dim = generated_latents.shape
        if branches != self.branch_mult:
            raise ValueError(f"Expected {self.branch_mult} latent branches, got {branches}.")
        x = generated_latents.permute(0, 2, 1, 3).reshape(
            branches * num_pos * bsz, latent_dim
        )
        x_detached = x.detach()

        with torch.no_grad():
            t = torch.randn(x.shape[0], device=x.device).sigmoid()
            noise = torch.randn_like(x_detached)
            x_t = (1.0 - t.view(-1, 1)) * noise + t.view(-1, 1) * x_detached

            teacher_head = self.teacher.head
            fake_head = unwrap_model(self.fake_score_head)
            cond = self._flatten_conditions(conds, bsz, num_pos)
            real_x0 = self._score_x0_predictions(teacher_head.net, x_t, t, cond)
            fake_x0 = self._score_x0_predictions(fake_head, x_t, t, cond)
            p_real = x_detached - real_x0
            p_fake = x_detached - fake_x0
            weight = p_real.abs().mean(dim=1, keepdim=True).clamp_min(self.dm_eps)
            grad = torch.nan_to_num((p_real - p_fake) / weight)

        branch_size = num_pos * bsz
        target = (x_detached - grad).detach()
        cond_loss = 0.5 * F.mse_loss(
            x[:branch_size], target[:branch_size], reduction="mean"
        )
        uncond_loss = 0.5 * F.mse_loss(
            x[branch_size:], target[branch_size:], reduction="mean"
        )
        loss = 0.5 * (cond_loss + uncond_loss)
        cond_grad = grad[:branch_size]
        uncond_grad = grad[branch_size:]
        cond_gap = (real_x0[:branch_size] - fake_x0[:branch_size]).abs().mean()
        uncond_gap = (real_x0[branch_size:] - fake_x0[branch_size:]).abs().mean()
        return loss, {
            "dm_grad_norm": grad.norm().detach(),
            "dm_real_fake_gap": (real_x0 - fake_x0).abs().mean().detach(),
            "dm_cond_loss": cond_loss.detach(),
            "dm_uncond_loss": uncond_loss.detach(),
            "dm_cond_grad_norm": cond_grad.norm().detach(),
            "dm_uncond_grad_norm": uncond_grad.norm().detach(),
            "dm_cond_real_fake_gap": cond_gap.detach(),
            "dm_uncond_real_fake_gap": uncond_gap.detach(),
        }

    def fake_score_loss(self, generated_latents, conds, position_indices=None):
        generated_latents, conds, _positions = self._select_positions(
            generated_latents, conds, position_indices
        )
        branches, bsz, num_pos, latent_dim = generated_latents.shape
        if branches != self.branch_mult:
            raise ValueError(f"Expected {self.branch_mult} latent branches, got {branches}.")
        x = generated_latents.detach().permute(0, 2, 1, 3).reshape(
            branches * num_pos * bsz, latent_dim
        )
        t = torch.randn(x.shape[0], device=x.device).sigmoid()
        noise = torch.randn_like(x)
        x_t = (1.0 - t.view(-1, 1)) * noise + t.view(-1, 1) * x
        target_velocity = x - noise

        cond = self._flatten_conditions(conds, bsz, num_pos)
        pred_velocity = self._head_forward(self.fake_score_head, x_t, t, cond)
        per_token = (pred_velocity.float() - target_velocity.float()).pow(2).mean(dim=1)
        branch_size = num_pos * bsz
        cond_loss = per_token[:branch_size].mean()
        uncond_loss = per_token[branch_size:].mean()
        return 0.5 * (cond_loss + uncond_loss), {
            "fake_score_cond_loss": cond_loss.detach(),
            "fake_score_uncond_loss": uncond_loss.detach(),
        }
