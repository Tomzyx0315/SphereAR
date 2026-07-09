from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def squared_sum(pred, target):
    diff = pred.float() - target.float()
    return diff.pow(2).sum(dim=1)


def adaptive_weight(loss, norm_p=1.0, norm_eps=0.01):
    weight = (loss + norm_eps).pow(norm_p)
    return loss / weight.detach()


def tensor_rms(value):
    return value.float().pow(2).mean().sqrt().detach()


class SphereARMeanFlowTrainer(nn.Module):
    """Improved MeanFlow training on SphereAR latent tokens."""

    def __init__(
        self,
        model,
        meanflow_head,
        t_min=0.0,
        t_max=1.0,
        time_logit_mean=-0.4,
        time_logit_std=1.0,
        data_proportion=0.5,
        cfg_omega=8.0,
        cfg_t_min=0.4,
        cfg_t_max=0.65,
        class_dropout_prob=0.1,
        norm_p=1.0,
        norm_eps=0.01,
        tangent_warmup_steps=0,
    ):
        super().__init__()
        self.model = model
        self.meanflow_head = meanflow_head
        self.t_min = t_min
        self.t_max = t_max
        self.time_logit_mean = time_logit_mean
        self.time_logit_std = time_logit_std
        self.data_proportion = data_proportion
        self.cfg_omega = cfg_omega
        self.cfg_t_min = cfg_t_min
        self.cfg_t_max = cfg_t_max
        self.class_dropout_prob = class_dropout_prob
        self.norm_p = norm_p
        self.norm_eps = norm_eps
        self.tangent_warmup_steps = int(tangent_warmup_steps)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def non_decay_keys(self):
        if hasattr(self.model, "non_decay_keys"):
            return [f"model.{key}" for key in self.model.non_decay_keys()]
        return []

    @torch.no_grad()
    def encode_real_latents(self, images):
        latents, _ = self.model.vae.encode(images)
        return latents

    def training_conditions(self, class_id, clean_latents):
        model = self.model
        cond_null = torch.ones_like(class_id) * model.num_classes
        class_for_ar = torch.cat([class_id, cond_null], dim=0)
        clean_for_ar = torch.cat([clean_latents, clean_latents], dim=0)

        bsz = class_for_ar.shape[0]
        class_tokens = model.cls_embedding(class_for_ar).view(
            bsz, model.cls_token_num, -1
        )
        prefix_tokens = model.proj_in(clean_for_ar[:, :-1, :])
        x = torch.cat([class_tokens, prefix_tokens], dim=1)
        x = model.emb_norm(x)
        if model.grad_checkpointing and self.training:
            for layer in model.layers:
                block = partial(layer.forward, freqs_cis=model.freqs_cis)
                x = checkpoint(block, x, use_reentrant=False)
        else:
            for layer in model.layers:
                x = layer(x, model.freqs_cis)
        x = x[:, -model.h * model.w :, :]
        x = model.norm(x)
        return x + model.pos_for_diff.weight

    def _cond_pair_for_positions(self, conds, positions):
        bsz = conds.shape[0] // 2
        conds = conds.view(2, bsz, conds.shape[1], conds.shape[2])
        conds = conds[:, :, positions, :]
        cond = conds[0].reshape(-1, conds.shape[-1])
        uncond = conds[1].reshape(-1, conds.shape[-1])
        return cond, uncond

    def _sample_tr(self, bsz, device):
        if not (0.0 <= self.t_min < self.t_max <= 1.0):
            raise ValueError(
                f"iMF times must satisfy 0 <= t_min < t_max <= 1, got "
                f"{self.t_min}, {self.t_max}"
            )
        if not (0.0 <= self.data_proportion <= 1.0):
            raise ValueError(
                f"data_proportion must be in [0, 1], got {self.data_proportion}"
            )

        t0 = torch.sigmoid(
            torch.randn(bsz, device=device) * self.time_logit_std
            + self.time_logit_mean
        )
        r0 = torch.sigmoid(
            torch.randn(bsz, device=device) * self.time_logit_std
            + self.time_logit_mean
        )

        t0 = self.t_min + (self.t_max - self.t_min) * t0
        r0 = self.t_min + (self.t_max - self.t_min) * r0
        t = torch.maximum(t0, r0)
        r = torch.minimum(t0, r0)

        fm_count = int(bsz * self.data_proportion)
        fm_mask = torch.arange(bsz, device=device) < fm_count
        r = torch.where(fm_mask, t, r)
        h = t - r
        return r, t, h, fm_mask.float()

    def _fixed_cfg_conditions(self, bsz, device, fm_mask):
        omega = torch.full((bsz,), self.cfg_omega, device=device)
        t_min = torch.full((bsz,), self.cfg_t_min, device=device)
        t_max = torch.full((bsz,), self.cfg_t_max, device=device)
        is_fm = fm_mask > 0
        t_min = torch.where(is_fm, torch.zeros_like(t_min), t_min)
        t_max = torch.where(is_fm, torch.ones_like(t_max), t_max)
        return omega, t_min, t_max

    def _expand_image_values(self, values, num_positions):
        return values.view(-1, 1).expand(-1, num_positions).reshape(-1)

    def _ddp_zero_anchor(self, loss):
        anchor = loss.new_zeros(())
        for param in self.parameters():
            if param.requires_grad and param.numel() > 0:
                anchor = anchor + param.reshape(-1)[0].float() * 0.0
        return anchor

    def meanflow_loss(
        self,
        class_id,
        clean_latents,
        position_indices=None,
        ema_head=None,
        teacher=None,
        log_metrics=False,
        tangent_warmup=None,
    ):
        bsz, seq_len, latent_dim = clean_latents.shape
        if position_indices is None:
            positions = torch.arange(seq_len, device=clean_latents.device)
        else:
            positions = position_indices.to(clean_latents.device)
        num_pos = positions.numel()

        conds = self.training_conditions(class_id, clean_latents)
        cond, uncond = self._cond_pair_for_positions(conds, positions)
        x0 = clean_latents[:, positions, :].reshape(-1, latent_dim).float()
        noise = torch.randn_like(x0)

        r_img, t_img, h_img, fm_mask_img = self._sample_tr(bsz, clean_latents.device)
        omega_img, cfg_t_min_img, cfg_t_max_img = self._fixed_cfg_conditions(
            bsz, clean_latents.device, fm_mask_img
        )

        r = self._expand_image_values(r_img, num_pos)
        t = self._expand_image_values(t_img, num_pos)
        h = self._expand_image_values(h_img, num_pos)
        fm_mask = self._expand_image_values(fm_mask_img, num_pos)
        omega = self._expand_image_values(omega_img, num_pos)
        cfg_t_min = self._expand_image_values(cfg_t_min_img, num_pos)
        cfg_t_max = self._expand_image_values(cfg_t_max_img, num_pos)

        z_t = (1.0 - t).view(-1, 1) * x0 + t.view(-1, 1) * noise
        v_t = noise - x0

        no_cfg = self.cfg_omega == 1.0
        if no_cfg:
            v_c = v_t
            v_u = v_t
            v_g = v_t.clone()
            cfg_delta = torch.zeros_like(v_t)
        else:
            # Target velocities v_c/v_u are always detached (no grad flows back
            # into the student here). Two sources of the target-side conditioning:
            #   - teacher given  -> EMA-teacher *backbone* conditioning + EMA head
            #     (option 2: stable conditioning, costs one extra backbone forward)
            #   - teacher None   -> online backbone conditioning + (EMA or online) head
            #     (option 1: cheap; the online backbone keeps its gradient path)
            if teacher is not None:
                with torch.no_grad():
                    conds_t = teacher.training_conditions(class_id, clean_latents)
                cond_t, uncond_t = self._cond_pair_for_positions(conds_t, positions)
                target_head = teacher.meanflow_head
            else:
                cond_t, uncond_t = cond, uncond
                target_head = ema_head if ema_head is not None else self.meanflow_head
            with torch.no_grad():
                v_out = target_head(
                    torch.cat([z_t, z_t], dim=0),
                    torch.cat([t, t], dim=0),
                    None,
                    torch.cat([cond_t, uncond_t], dim=0),
                    mode="v",
                )
                v_c, v_u = v_out.chunk(2, dim=0)
            cfg_delta_fm = v_c - v_u
            coef = (1.0 - 1.0 / omega).view(-1, 1)
            v_g_fm = v_t + coef * cfg_delta_fm

            in_interval = (t >= cfg_t_min) & (t <= cfg_t_max)
            interval_omega = torch.where(in_interval, omega, torch.ones_like(omega))
            cfg_delta = v_c - v_u
            interval_coef = (1.0 - 1.0 / interval_omega).view(-1, 1)
            v_g = v_t + interval_coef * cfg_delta
            v_g = torch.where(fm_mask.bool().view(-1, 1), v_g_fm, v_g)

        if self.class_dropout_prob > 0.0:
            num_drop = (
                torch.rand(bsz, device=x0.device) < self.class_dropout_prob
            ).sum()
            drop_img = torch.arange(bsz, device=x0.device) < num_drop
            drop_mask = self._expand_image_values(drop_img.float(), num_pos).bool()
            cond_for_u = torch.where(drop_mask.view(-1, 1), uncond, cond)
            v_g = torch.where(drop_mask.view(-1, 1), v_t, v_g)
        else:
            drop_mask = torch.zeros(x0.shape[0], device=x0.device, dtype=torch.bool)
            cond_for_u = cond

        v_g = v_g.detach()
        if tangent_warmup is None:
            tangent_warmup_tensor = torch.ones((), device=x0.device, dtype=torch.float32)
        else:
            tangent_warmup_tensor = torch.as_tensor(
                tangent_warmup, device=x0.device, dtype=torch.float32
            ).clamp(0.0, 1.0)

        def fn(z_arg, t_arg, r_arg):
            return self.meanflow_head(
                z_arg,
                t_arg,
                t_arg - r_arg,
                cond_for_u,
                mode="both",
            )

        u, dudt, v_for_loss = torch.func.jvp(
            fn,
            (z_t, t, r),
            (
                v_c.detach(),
                torch.ones_like(t) * tangent_warmup_tensor,
                torch.zeros_like(r),
            ),
            has_aux=True,
        )
        correction = h.view(-1, 1) * dudt.detach()
        compound_u = u + correction

        loss_u_per_token = squared_sum(compound_u, v_g).view(bsz, num_pos)
        loss_v_per_token = squared_sum(v_for_loss, v_g).view(bsz, num_pos)
        loss_u_raw = loss_u_per_token.sum(dim=1)
        loss_v_raw = loss_v_per_token.sum(dim=1)
        loss_u_adaptive = adaptive_weight(loss_u_raw, self.norm_p, self.norm_eps)
        loss_v_adaptive = adaptive_weight(loss_v_raw, self.norm_p, self.norm_eps)
        loss_values = loss_u_adaptive + loss_v_adaptive
        loss = loss_values.mean()
        if self.training:
            loss = loss + self._ddp_zero_anchor(loss)

        logs = {}
        if log_metrics:
            logs = {
                "imf_h": h_img.mean().detach(),
                "imf_t": t_img.mean().detach(),
                "imf_flow_matching_frac": fm_mask_img.mean().detach(),
                "imf_cfg_omega": omega_img.mean().detach(),
                "imf_cfg_t_min": cfg_t_min_img.mean().detach(),
                "imf_cfg_t_max": cfg_t_max_img.mean().detach(),
                "imf_class_dropout_frac": drop_mask.float().mean().detach(),
                "imf_loss_u": (compound_u.float() - v_g.float()).pow(2).mean().detach(),
                "imf_loss_v": (v_for_loss.float() - v_g.float()).pow(2).mean().detach(),
                "imf_loss_u_raw": loss_u_raw.mean().detach(),
                "imf_loss_v_raw": loss_v_raw.mean().detach(),
                "imf_loss_u_adaptive": loss_u_adaptive.mean().detach(),
                "imf_loss_v_adaptive": loss_v_adaptive.mean().detach(),
                "imf_u_rms": tensor_rms(u),
                "imf_correction_rms": tensor_rms(correction),
                "imf_compound_u_rms": tensor_rms(compound_u),
                "imf_v_rms": tensor_rms(v_for_loss),
                "imf_vg_rms": tensor_rms(v_g),
                "imf_vt_rms": tensor_rms(v_t),
                "imf_vc_rms": tensor_rms(v_c),
                "imf_vu_rms": tensor_rms(v_u),
                "imf_cfg_delta_rms": tensor_rms(cfg_delta),
                "imf_dudt_rms": tensor_rms(dudt),
                "imf_tangent_warmup": tangent_warmup_tensor.detach(),
                "imf_cond_delta_rms": tensor_rms(cond - uncond),
                "imf_u_final_weight_rms": tensor_rms(
                    self.meanflow_head.net.final_layer.linear.weight
                ),
                "imf_v_final_weight_rms": tensor_rms(
                    self.meanflow_head.v_final_layer.linear.weight
                ),
                "imf_u_final_bias_rms": tensor_rms(
                    self.meanflow_head.net.final_layer.linear.bias
                ),
                "imf_v_final_bias_rms": tensor_rms(
                    self.meanflow_head.v_final_layer.linear.bias
                ),
                "imf_num_positions": torch.tensor(float(num_pos), device=x0.device),
            }
        return loss, logs

    def forward(
        self,
        images,
        class_id,
        position_indices=None,
        ema_head=None,
        teacher=None,
        log_metrics=False,
        tangent_warmup=None,
    ):
        clean_latents = self.encode_real_latents(images)
        return self.meanflow_loss(
            class_id,
            clean_latents,
            position_indices,
            ema_head=ema_head,
            teacher=teacher,
            log_metrics=log_metrics,
            tangent_warmup=tangent_warmup,
        )

    @torch.no_grad()
    def generate_latents_autoregressive(self, class_id, num_steps=1, cfg_scale=1.0):
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        model = self.model
        head = unwrap_model(self.meanflow_head)

        bsz = class_id.shape[0]
        use_cfg = cfg_scale != 1.0

        if use_cfg:
            null_class = torch.full_like(class_id, model.num_classes)
            ar_class = torch.cat([class_id, null_class], dim=0)
            model.enable_kv_cache(bsz * 2)
            class_tokens = model.cls_embedding(ar_class).view(
                bsz * 2, model.cls_token_num, -1
            )
        else:
            model.enable_kv_cache(bsz)
            class_tokens = model.cls_embedding(class_id).view(
                bsz, model.cls_token_num, -1
            )

        t_steps = torch.linspace(
            1.0,
            0.0,
            num_steps + 1,
            device=class_id.device,
            dtype=torch.float32,
        )

        latents = []
        last_pred = None
        for pos in range(model.h * model.w):
            if pos == 0:
                x = model.forward_model(class_tokens, 0, model.cls_token_num)
            else:
                ar_input = model.proj_in(last_pred)
                if use_cfg:
                    ar_input = ar_input.repeat(2, 1, 1)
                x = model.forward_model(
                    ar_input,
                    pos + model.cls_token_num - 1,
                    pos + model.cls_token_num,
                )

            pos_embed = model.pos_for_diff.weight[pos : pos + 1, :]
            if use_cfg:
                full_cond = x[:, -1:, :] + pos_embed
                full_cond = full_cond.view(-1, full_cond.shape[-1])
                cond = full_cond[:bsz]
                uncond = full_cond[bsz:]
            else:
                cond = x[:, -1:, :] + pos_embed
                cond = cond.view(-1, cond.shape[-1])

            z = torch.randn(
                bsz,
                model.latent_dim,
                device=class_id.device,
                dtype=cond.dtype,
            )
            for step_idx in range(num_steps):
                t = t_steps[step_idx]
                r = t_steps[step_idx + 1]
                h = torch.full(
                    (bsz,),
                    float(t.item() - r.item()),
                    device=class_id.device,
                    dtype=torch.float32,
                )
                t_batch = torch.full(
                    (bsz,),
                    float(t.item()),
                    device=class_id.device,
                    dtype=torch.float32,
                )
                if use_cfg:
                    u_cond = head(z, t_batch, h, cond, mode="u")
                    u_uncond = head(z, t_batch, h, uncond, mode="u")
                    u = u_uncond + cfg_scale * (u_cond - u_uncond)
                else:
                    u = head(z, t_batch, h, cond, mode="u")
                z = z - h.view(-1, 1).to(dtype=z.dtype) * u
                z = F.normalize(z.float(), dim=-1) * (model.latent_dim**0.5)
                z = z.to(dtype=cond.dtype)

            pred = model.vae.normalize(z.view(bsz, 1, -1))
            latents.append(pred)
            last_pred = pred

        return torch.cat(latents, dim=1)

    def decode_latents(self, latents):
        return self.model.vae.decode(latents)
