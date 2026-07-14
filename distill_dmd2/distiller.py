from contextlib import nullcontext

import torch
import torch.nn.functional as F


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
        teacher_score_cfg=True,
        fake_score_cfg=True,
        student_sample_cfg_mode="x_space",
        gan_loss_type="non-saturating",
        dm_eps=1e-6,
    ):
        self.teacher = teacher
        self.student_head = student_head
        self.fake_score_head = fake_score_head
        self.discriminator = discriminator
        self.cfg_scale = cfg_scale
        self.cfg_schedule = cfg_schedule
        self.teacher_score_cfg = teacher_score_cfg
        self.fake_score_cfg = fake_score_cfg
        if cfg_schedule not in ("linear", "constant", "random"):
            raise ValueError(f"Unknown cfg schedule: {cfg_schedule}")
        if student_sample_cfg_mode not in ("none", "x_space", "adapter"):
            raise ValueError(
                f"Unknown student sample CFG mode: {student_sample_cfg_mode}"
            )
        self.student_sample_cfg_mode = student_sample_cfg_mode
        self.gan_loss_type = gan_loss_type
        self.dm_eps = dm_eps

    @property
    def device(self):
        return next(self.teacher.parameters()).device

    @property
    def cfg_mult(self):
        return 2 if self.cfg_scale > 1.0 else 1

    @property
    def student_x_space_cfg(self):
        """Whether the student generator and sampling use x-space CFG."""
        return self.student_sample_cfg_mode == "x_space"

    @property
    def student_adapter_cfg(self):
        """Whether the student generator receives CFG scale through its adapter."""
        return self.student_sample_cfg_mode == "adapter"

    def _cfg_at_pos(self, pos):
        if self.cfg_scale <= 1.0:
            return 1.0
        if self.cfg_schedule == "constant":
            return self.cfg_scale
        if self.cfg_schedule == "linear":
            seq_len = self.teacher.h * self.teacher.w
            return 1.0 + (self.cfg_scale - 1.0) * pos / seq_len
        if self.cfg_schedule == "random":
            return None
        raise ValueError(f"Unknown cfg schedule: {self.cfg_schedule}")

    def _combine_cfg(self, tensor, pos, cfg_values=None):
        if self.cfg_mult == 1:
            return tensor
        cond, uncond = torch.chunk(tensor, 2, dim=0)
        if cfg_values is None:
            cfg_values = self._cfg_tensor(pos, cond.shape[0], cond.device)
        cfg = cfg_values.to(device=tensor.device, dtype=tensor.dtype)
        cfg = cfg.view(cfg.shape[0], *([1] * (tensor.ndim - 1)))
        return uncond + cfg * (cond - uncond)

    def _cfg_tensor(self, pos, bsz, device):
        if self.cfg_scale <= 1.0:
            value = 1.0
        elif self.cfg_schedule == "random":
            return 1.0 + (self.cfg_scale - 1.0) * torch.rand(
                (bsz,), device=device, dtype=torch.float32
            )
        else:
            value = self._cfg_at_pos(pos)
        return torch.full((bsz,), float(value), device=device, dtype=torch.float32)

    def _student_step(self, noise, cond, pos, cfg_values=None):
        student_head = (
            self.student_head if torch.is_grad_enabled() else unwrap_model(self.student_head)
        )
        if cfg_values is None:
            cfg_values = self._cfg_tensor(pos, noise.shape[0], noise.device)
        cfg_value = None
        if self.student_adapter_cfg:
            cfg_value = cfg_values
        if self.student_x_space_cfg and self.cfg_mult == 2:
            noise = torch.cat([noise, noise], dim=0)
        pred = student_head(noise, cond, cfg_scale=cfg_value)
        if self.student_x_space_cfg:
            pred = self._combine_cfg(pred, pos, cfg_values=cfg_values)
        pred = self.teacher.vae.normalize(pred.view(pred.shape[0], 1, -1))
        return pred

    def _student_conditions(self, conds, bsz):
        """Conditions consumed by the student generator.

        In ``x_space`` mode the student runs cond/null CFG, so it needs the
        full cond/null condition stack (``2*bsz``). In ``none`` and ``adapter``
        modes it only uses the conditional half.
        """
        if self.student_x_space_cfg:
            return conds
        return self._conditional_conditions(conds, bsz)

    def _conditional_conditions(self, conds, bsz):
        if conds.shape[0] == bsz:
            return conds
        if conds.shape[0] == 2 * bsz:
            return conds[:bsz]
        raise ValueError(
            f"Condition batch {conds.shape[0]} is incompatible with latent batch {bsz}."
        )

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
    def prefix_conditions(self, class_id, prefix_latents, teacher_score_cfg=True):
        teacher = self.teacher
        use_teacher_cfg = self.teacher_score_cfg and teacher_score_cfg
        cfg_mult = (
            self.cfg_mult
            if (use_teacher_cfg or self.fake_score_cfg or self.student_x_space_cfg)
            else 1
        )
        if cfg_mult == 2:
            cond_null = torch.ones_like(class_id) * teacher.num_classes
            class_for_ar = torch.cat([class_id, cond_null], dim=0)
            prefix_latents = torch.cat([prefix_latents, prefix_latents], dim=0)
        else:
            class_for_ar = class_id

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
        student_conds = self._student_conditions(conds, bsz)
        latents = []
        cfg_values = []
        head_context = nullcontext() if requires_grad else torch.no_grad()
        with head_context:
            for pos in range(seq_len):
                cond = student_conds[:, pos, :]
                noise = torch.randn(
                    bsz, self.teacher.latent_dim, device=class_id.device
                )
                cfg_for_pos = self._cfg_tensor(pos, bsz, class_id.device)
                latents.append(self._student_step(noise, cond, pos, cfg_for_pos))
                cfg_values.append(cfg_for_pos)
        return torch.cat(latents, dim=1), torch.stack(cfg_values, dim=1)

    def generate_latents_real_prefix(
        self,
        class_id,
        real_latents,
        requires_grad,
        teacher_score_cfg=True,
    ):
        if real_latents is None:
            raise ValueError("real prefix mode requires real_latents.")
        conds = self.prefix_conditions(
            class_id, real_latents, teacher_score_cfg=teacher_score_cfg
        )
        latents, cfg_values = self._generate_from_conditions(
            class_id, conds, requires_grad
        )
        return latents, conds, cfg_values

    @torch.no_grad()
    def generate_latents_autoregressive(self, class_id):
        """Generate a full latent grid by feeding student tokens back to the AR trunk."""
        teacher = self.teacher
        cfg_mult = self.cfg_mult if self.student_x_space_cfg else 1
        if cfg_mult == 2:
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
        for pos in range(teacher.h * teacher.w):
            if pos == 0:
                x = self._run_ar_step(class_tokens, 0, teacher.cls_token_num)
            else:
                ar_token = teacher.proj_in(last_pred)
                x = self._run_ar_step(
                    ar_token,
                    pos + teacher.cls_token_num - 1,
                    pos + teacher.cls_token_num,
                )
            cond = x[:, -1:, :] + teacher.pos_for_diff.weight[pos : pos + 1, :]
            cond_flat = cond.view(-1, cond.shape[-1])
            conds.append(cond_flat)
            student_cond = (
                cond_flat[:act_bsz]
                if (cfg_mult == 2 and not self.student_x_space_cfg)
                else cond_flat
            )

            noise = torch.randn(act_bsz, teacher.latent_dim, device=class_id.device)
            cfg_for_pos = self._cfg_tensor(pos, act_bsz, class_id.device)
            pred = self._student_step(noise, student_cond, pos, cfg_for_pos)
            latents.append(pred)
            last_pred = pred if cfg_mult == 1 else torch.cat([pred, pred], dim=0)

        return torch.cat(latents, dim=1), torch.stack(conds, dim=1)

    def generate_latents(
        self,
        class_id,
        requires_grad,
        real_latents=None,
        teacher_score_cfg=True,
    ):
        return self.generate_latents_real_prefix(
            class_id,
            real_latents=real_latents,
            requires_grad=requires_grad,
            teacher_score_cfg=teacher_score_cfg,
        )

    def decode_latents(self, latents):
        return self.teacher.vae.decode(latents)

    def _score_x0_prediction(
        self, score_head, x_t, t, cond, pos, use_cfg=False, cfg_values=None
    ):
        if use_cfg and self.cfg_mult == 2:
            x_t_in = torch.cat([x_t, x_t], dim=0)
            t_in = torch.cat([t, t], dim=0)
        else:
            x_t_in = x_t
            t_in = t
        velocity = score_head(x_t_in, t_in, cond)
        if use_cfg:
            velocity = self._combine_cfg(velocity, pos, cfg_values=cfg_values)
        return x_t + (1.0 - t.view(-1, 1)) * velocity

    def _select_cfg_values(self, cfg_values, bsz, num_pos, device):
        if cfg_values is None:
            return None
        if cfg_values.ndim != 2 or cfg_values.shape[0] != bsz:
            raise ValueError(
                f"CFG values must have shape [batch, positions], got {cfg_values.shape}."
            )
        if cfg_values.shape[1] != num_pos:
            raise ValueError(
                f"CFG values have {cfg_values.shape[1]} positions, expected {num_pos}."
            )
        return cfg_values.to(device)

    def distribution_matching_loss(self, generated_latents, conds, cfg_values=None):
        bsz, num_pos, latent_dim = generated_latents.shape
        positions = torch.arange(num_pos, device=generated_latents.device)
        cfg_values = self._select_cfg_values(
            cfg_values, bsz, num_pos, generated_latents.device
        )
        x = generated_latents.permute(1, 0, 2).reshape(num_pos * bsz, latent_dim)
        x_detached = x.detach()

        with torch.no_grad():
            t = torch.randn(x.shape[0], device=x.device).sigmoid()
            noise = torch.randn_like(x_detached)
            x_t = (1.0 - t.view(-1, 1)) * noise + t.view(-1, 1) * x_detached

            teacher_head = self.teacher.head
            fake_head = unwrap_model(self.fake_score_head)
            has_null_conditions = conds.shape[0] == 2 * bsz
            if has_null_conditions:
                cond_by_branch = conds.reshape(2, bsz, num_pos, -1)
            else:
                cond_token_major = conds.permute(1, 0, 2).reshape(num_pos * bsz, -1)
            use_teacher_cfg = self.teacher_score_cfg and self.cfg_mult == 2
            use_fake_cfg = self.fake_score_cfg and self.cfg_mult == 2

            real_x0 = []
            fake_x0 = []
            for pos_idx, pos_tensor in enumerate(positions):
                pos = int(pos_tensor.item())
                token_slice = slice(pos_idx * bsz, (pos_idx + 1) * bsz)
                cfg_for_pos = (
                    cfg_values[:, pos_idx] if cfg_values is not None else None
                )
                if has_null_conditions:
                    cond_cond = cond_by_branch[0, :, pos_idx, :]
                    cond_uncond = cond_by_branch[1, :, pos_idx, :]
                else:
                    cond_cond = cond_token_major[token_slice]
                    cond_uncond = None
                if use_teacher_cfg:
                    if cond_uncond is None:
                        raise ValueError("Teacher score CFG requires null conditions.")
                    cond_teacher = torch.cat([cond_cond, cond_uncond], dim=0)
                else:
                    cond_teacher = cond_cond
                if use_fake_cfg:
                    if cond_uncond is None:
                        raise ValueError("Fake score CFG requires null conditions.")
                    fake_cond = torch.cat([cond_cond, cond_uncond], dim=0)
                else:
                    fake_cond = cond_cond
                real_x0.append(
                    self._score_x0_prediction(
                        teacher_head.net,
                        x_t[token_slice],
                        t[token_slice],
                        cond_teacher,
                        pos,
                        use_cfg=use_teacher_cfg,
                        cfg_values=cfg_for_pos,
                    )
                )
                fake_x0.append(
                    self._score_x0_prediction(
                        fake_head,
                        x_t[token_slice],
                        t[token_slice],
                        fake_cond,
                        pos,
                        use_cfg=use_fake_cfg,
                        cfg_values=cfg_for_pos,
                    )
                )

            real_x0 = torch.cat(real_x0, dim=0)
            fake_x0 = torch.cat(fake_x0, dim=0)
            p_real = x_detached - real_x0
            p_fake = x_detached - fake_x0
            weight = p_real.abs().mean(dim=1, keepdim=True).clamp_min(self.dm_eps)
            grad = torch.nan_to_num((p_real - p_fake) / weight)

        loss = 0.5 * F.mse_loss(x, (x_detached - grad).detach(), reduction="mean")
        return loss, {
            "dm_grad_norm": grad.norm().detach(),
            "dm_real_fake_gap": (real_x0 - fake_x0).abs().mean().detach(),
        }

    def fake_score_loss(self, generated_latents, conds):
        bsz, num_pos, latent_dim = generated_latents.shape
        x = (
            generated_latents.detach()
            .permute(1, 0, 2)
            .reshape(num_pos * bsz, latent_dim)
        )
        t = torch.randn(x.shape[0], device=x.device).sigmoid()
        noise = torch.randn_like(x)
        x_t = (1.0 - t.view(-1, 1)) * noise + t.view(-1, 1) * x
        target_velocity = x - noise

        use_fake_cfg = self.fake_score_cfg and self.cfg_mult == 2
        if use_fake_cfg:
            cond_by_branch = conds.reshape(2, bsz, num_pos, -1)
            cond = torch.cat(
                [
                    cond_by_branch[0].permute(1, 0, 2).reshape(num_pos * bsz, -1),
                    cond_by_branch[1].permute(1, 0, 2).reshape(num_pos * bsz, -1),
                ],
                dim=0,
            )
            x_t = torch.cat([x_t, x_t], dim=0)
            t = torch.cat([t, t], dim=0)
            target_velocity = torch.cat([target_velocity, target_velocity], dim=0)
        else:
            cond = self._conditional_conditions(conds, bsz)
            cond = cond.permute(1, 0, 2).reshape(num_pos * bsz, -1)

        pred_velocity = self.fake_score_head(x_t, t, cond)
        return F.mse_loss(pred_velocity, target_velocity, reduction="mean")
