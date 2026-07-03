from functools import partial

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def squared_sum(pred, target):
    diff = pred.float() - target.float()
    return diff.pow(2).sum(dim=1)


def adaptive_weight(loss, norm_p=1.0, norm_eps=0.01):
    weight = (loss + norm_eps).pow(norm_p)
    return loss / weight.detach()


class SphereARMeanFlowTrainer(nn.Module):
    """Improved MeanFlow training on SphereAR latent tokens."""

    def __init__(
        self,
        model,
        meanflow_head,
        t_min=0.0,
        t_max=1.0,
        time_sampler="logit-normal",
        time_logit_mean=-0.4,
        time_logit_std=1.0,
        data_proportion=0.5,
        cfg_omega_max=8.0,
        cfg_beta=1.0,
        class_dropout_prob=0.1,
        norm_p=1.0,
        norm_eps=0.01,
        sample_omega=7.5,
        sample_t_min=0.4,
        sample_t_max=0.65,
    ):
        super().__init__()
        self.model = model
        self.meanflow_head = meanflow_head
        self.t_min = t_min
        self.t_max = t_max
        self.time_sampler = time_sampler
        self.time_logit_mean = time_logit_mean
        self.time_logit_std = time_logit_std
        self.data_proportion = data_proportion
        self.cfg_omega_max = cfg_omega_max
        self.cfg_beta = cfg_beta
        self.class_dropout_prob = class_dropout_prob
        self.norm_p = norm_p
        self.norm_eps = norm_eps
        self.sample_omega = sample_omega
        self.sample_t_min = sample_t_min
        self.sample_t_max = sample_t_max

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

        if self.time_sampler == "uniform":
            t0 = torch.rand(bsz, device=device)
            r0 = torch.rand(bsz, device=device)
        elif self.time_sampler == "logit-normal":
            t0 = torch.sigmoid(
                torch.randn(bsz, device=device) * self.time_logit_std
                + self.time_logit_mean
            )
            r0 = torch.sigmoid(
                torch.randn(bsz, device=device) * self.time_logit_std
                + self.time_logit_mean
            )
        else:
            raise ValueError(f"Unknown iMF time sampler: {self.time_sampler}")

        t0 = self.t_min + (self.t_max - self.t_min) * t0
        r0 = self.t_min + (self.t_max - self.t_min) * r0
        t = torch.maximum(t0, r0)
        r = torch.minimum(t0, r0)

        fm_count = int(bsz * self.data_proportion)
        fm_mask = torch.arange(bsz, device=device) < fm_count
        r = torch.where(fm_mask, t, r)
        h = t - r
        return r, t, h, fm_mask.float()

    def _sample_cfg_scale(self, bsz, device):
        if self.cfg_omega_max <= 1.0:
            return torch.ones(bsz, device=device)
        u = torch.rand(bsz, device=device)
        s_max = torch.tensor(self.cfg_omega_max - 1.0, device=device)
        if self.cfg_beta == 1.0:
            return torch.exp(u * torch.log1p(s_max))

        beta = torch.tensor(self.cfg_beta, device=device)
        log_base = (1.0 - beta) * torch.log1p(s_max)
        log_inner = torch.log1p(u * torch.expm1(log_base))
        return torch.exp(log_inner / (1.0 - beta))

    def _sample_cfg_interval(self, bsz, device, fm_mask):
        t_min = torch.rand(bsz, device=device) * 0.5
        t_max = 0.5 + torch.rand(bsz, device=device) * 0.5
        is_fm = fm_mask > 0
        t_min = torch.where(is_fm, torch.zeros_like(t_min), t_min)
        t_max = torch.where(is_fm, torch.ones_like(t_max), t_max)
        return t_min, t_max

    def _expand_image_values(self, values, num_positions):
        return values.view(-1, 1).expand(-1, num_positions).reshape(-1)

    def _ddp_zero_anchor(self, loss):
        anchor = loss.new_zeros(())
        for param in self.parameters():
            if param.requires_grad and param.numel() > 0:
                anchor = anchor + param.reshape(-1)[0].float() * 0.0
        return anchor

    def meanflow_loss(self, class_id, clean_latents, position_indices=None):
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
        omega_img = self._sample_cfg_scale(bsz, clean_latents.device)
        cfg_t_min_img, cfg_t_max_img = self._sample_cfg_interval(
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

        dummy_t_min = torch.zeros_like(t)
        dummy_t_max = torch.ones_like(t)
        zero_h = torch.zeros_like(t)

        with torch.no_grad():
            v_c_fm = self.meanflow_head(
                z_t,
                zero_h,
                cond,
                mode="v",
                omega=omega,
                t_min=dummy_t_min,
                t_max=dummy_t_max,
            )
            v_u = self.meanflow_head(
                z_t,
                zero_h,
                uncond,
                mode="v",
                omega=torch.ones_like(omega),
                t_min=dummy_t_min,
                t_max=dummy_t_max,
            )
        cfg_delta_fm = v_c_fm - v_u
        coef = (1.0 - 1.0 / omega).view(-1, 1)
        v_g_fm = v_t + coef * cfg_delta_fm

        in_interval = (t >= cfg_t_min) & (t <= cfg_t_max)
        interval_omega = torch.where(in_interval, omega, torch.ones_like(omega))
        with torch.no_grad():
            v_c = self.meanflow_head(
                z_t,
                zero_h,
                cond,
                mode="v",
                omega=interval_omega,
                t_min=dummy_t_min,
                t_max=dummy_t_max,
            )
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

        def fn(z_arg, t_arg, r_arg):
            return self.meanflow_head(
                z_arg,
                t_arg - r_arg,
                cond_for_u,
                mode="u",
                omega=omega,
                t_min=cfg_t_min,
                t_max=cfg_t_max,
            )

        # Keep the loss-carrying u/v outputs on a regular autograd path. The
        # JVP is only used for the stop-gradient derivative term in the iMF
        # target, so it should not build a reverse-mode graph through params.
        with torch.no_grad():
            _, dudt = torch.func.jvp(
                fn,
                (z_t, t, r),
                (v_c.detach(), torch.ones_like(t), torch.zeros_like(r)),
            )
        u, v_for_loss = self.meanflow_head(
            z_t,
            h,
            cond_for_u,
            mode="both",
            omega=omega,
            t_min=cfg_t_min,
            t_max=cfg_t_max,
        )
        compound_u = u + h.view(-1, 1) * dudt.detach()

        loss_u_per_token = squared_sum(compound_u, v_g).view(bsz, num_pos)
        loss_v_per_token = squared_sum(v_for_loss, v_g).view(bsz, num_pos)
        loss_u_raw = loss_u_per_token.sum(dim=1)
        loss_v_raw = loss_v_per_token.sum(dim=1)
        loss_values = adaptive_weight(
            loss_u_raw, self.norm_p, self.norm_eps
        ) + adaptive_weight(loss_v_raw, self.norm_p, self.norm_eps)
        loss = loss_values.mean()
        if self.training:
            loss = loss + self._ddp_zero_anchor(loss)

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
            "imf_num_positions": torch.tensor(float(num_pos), device=x0.device),
        }
        return loss, logs

    def forward(self, images, class_id, position_indices=None):
        clean_latents = self.encode_real_latents(images)
        return self.meanflow_loss(class_id, clean_latents, position_indices)

    @torch.no_grad()
    def generate_latents_autoregressive(self, class_id, num_steps=1):
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        model = self.model
        head = unwrap_model(self.meanflow_head)

        bsz = class_id.shape[0]
        act_bsz = class_id.shape[0]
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
                ar_token = model.proj_in(last_pred)
                x = model.forward_model(
                    ar_token,
                    pos + model.cls_token_num - 1,
                    pos + model.cls_token_num,
                )
            cond = x[:, -1:, :] + model.pos_for_diff.weight[pos : pos + 1, :]
            cond = cond.view(-1, cond.shape[-1])

            z = torch.randn(
                act_bsz,
                model.latent_dim,
                device=class_id.device,
                dtype=cond.dtype,
            )
            for step_idx in range(num_steps):
                t = t_steps[step_idx]
                r = t_steps[step_idx + 1]
                h = torch.full(
                    (act_bsz,),
                    float(t.item() - r.item()),
                    device=class_id.device,
                    dtype=torch.float32,
                )
                omega = torch.full_like(h, self.sample_omega)
                t_min = torch.full_like(h, self.sample_t_min)
                t_max = torch.full_like(h, self.sample_t_max)
                u = head(
                    z,
                    h,
                    cond,
                    mode="u",
                    omega=omega,
                    t_min=t_min,
                    t_max=t_max,
                )
                z = z - h.view(-1, 1).to(dtype=z.dtype) * u

            pred = model.vae.normalize(z.view(act_bsz, 1, -1))
            latents.append(pred)
            last_pred = pred

        return torch.cat(latents, dim=1)

    def decode_latents(self, latents):
        return self.model.vae.decode(latents)
