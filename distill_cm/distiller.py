import torch


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def tensor_rms(value):
    return value.detach().float().pow(2).mean().sqrt()


class SphereARSCMDistiller:
    """sCD trainer/sampler for SphereAR's latent-token diffusion head.

    Training intentionally supports only real prefix mode:
    clean image -> clean VAE latents -> frozen AR backbone conditions.
    """

    def __init__(
        self,
        teacher,
        scm_modules,
        target_head,
        cfg_scale=1.0,
        cfg_schedule="linear",
        guidance_mode="fixed",
        fixed_guidance_scale=2.0,
        train_guidance_min=1.0,
        train_guidance_max=2.0,
        proposal_mean=-0.8,
        proposal_std=1.6,
        t_min=0.0,
        t_max=1.0,
        prior_weighting="linear",
        tangent_norm="normalize",
        tangent_norm_eps=0.1,
        tangent_clip=1.0,
        tangent_warmup_steps=10000,
    ):
        self.teacher = teacher
        self.scm_modules = scm_modules
        self.target_head = target_head
        self.cfg_scale = cfg_scale
        self.cfg_schedule = cfg_schedule
        self.guidance_mode = guidance_mode
        self.fixed_guidance_scale = fixed_guidance_scale
        self.train_guidance_min = train_guidance_min
        self.train_guidance_max = train_guidance_max
        self.proposal_mean = proposal_mean
        self.proposal_std = proposal_std
        self.t_min = t_min
        self.t_max = t_max
        self.prior_weighting = prior_weighting
        self.tangent_norm = tangent_norm
        self.tangent_norm_eps = tangent_norm_eps
        self.tangent_clip = tangent_clip
        self.tangent_warmup_steps = tangent_warmup_steps
        if self.guidance_mode not in ("fixed", "flexible"):
            raise ValueError(f"Unknown guidance mode: {self.guidance_mode}")
        if self.fixed_guidance_scale <= 0:
            raise ValueError("--fixed-guidance-scale must be positive.")

    @property
    def device(self):
        return next(self.teacher.parameters()).device

    @property
    def online_head(self):
        return unwrap_model(self.scm_modules).head

    @property
    def weighting(self):
        return unwrap_model(self.scm_modules).weighting

    def _cfg_at_pos(self, pos, cfg_scale=None, cfg_schedule=None):
        if self.guidance_mode == "fixed":
            return self.fixed_guidance_scale
        cfg_scale = self.cfg_scale if cfg_scale is None else cfg_scale
        cfg_schedule = self.cfg_schedule if cfg_schedule is None else cfg_schedule
        if cfg_scale <= 1.0:
            return 1.0
        if cfg_schedule == "constant":
            return cfg_scale
        if cfg_schedule == "linear":
            seq_len = self.teacher.h * self.teacher.w
            return 1.0 + (cfg_scale - 1.0) * pos / seq_len
        raise ValueError(f"Unknown CFG schedule: {cfg_schedule}")

    def _sample_t(self, count, device):
        if not (0.0 <= self.t_min < self.t_max <= 1.0):
            raise ValueError(
                f"sCD times must satisfy 0 <= t_min < t_max <= 1, got "
                f"{self.t_min}, {self.t_max}"
            )
        log_tan = (
            torch.randn(count, device=device) * self.proposal_std
            + self.proposal_mean
        )
        # sCM samples log(sigma_d * tan(angle)) from N(Pmean, Pstd^2).
        # SphereAR's linear path has tan(angle) = noise_coeff / data_coeff
        # = (1 - t) / t, with per-dim latent std approximately one.
        t = torch.sigmoid(-log_tan)
        return t.clamp(self.t_min, self.t_max)

    def _sample_guidance_scale(self, count, device):
        if self.guidance_mode == "fixed":
            return torch.full(
                (count,),
                float(self.fixed_guidance_scale),
                device=device,
                dtype=torch.float32,
            )
        if self.train_guidance_max < self.train_guidance_min:
            raise ValueError(
                "--train-guidance-max must be >= --train-guidance-min, got "
                f"{self.train_guidance_max}, {self.train_guidance_min}"
            )
        if self.train_guidance_max == self.train_guidance_min:
            return torch.full(
                (count,),
                float(self.train_guidance_min),
                device=device,
                dtype=torch.float32,
            )
        return torch.empty(count, device=device).uniform_(
            self.train_guidance_min,
            self.train_guidance_max,
        )

    def _head_guidance_arg(self, guidance_scale):
        if self.guidance_mode == "fixed":
            return None
        return guidance_scale

    @torch.no_grad()
    def encode_clean_latents(self, images):
        latents, _ = self.teacher.vae.encode(images)
        return latents

    @torch.no_grad()
    def real_prefix_conditions(self, class_id, clean_latents):
        """Parallel AR conditioning from clean latents; the only training mode."""
        teacher = self.teacher
        bsz = class_id.shape[0]
        class_tokens = teacher.cls_embedding(class_id).view(
            bsz, teacher.cls_token_num, -1
        )
        prefix_tokens = teacher.proj_in(clean_latents[:, :-1, :])
        x = torch.cat([class_tokens, prefix_tokens], dim=1)

        x = teacher.emb_norm(x)
        for layer in teacher.layers:
            x = layer(x, teacher.freqs_cis)
        x = x[:, -teacher.h * teacher.w :, :]
        x = teacher.norm(x)
        return x + teacher.pos_for_diff.weight

    @torch.no_grad()
    def paired_real_prefix_conditions(self, class_id, clean_latents):
        """One AR pass for conditional and null-class real-prefix conditions."""
        teacher = self.teacher
        bsz = class_id.shape[0]
        null_class = torch.full_like(class_id, teacher.num_classes)
        paired_class = torch.cat([class_id, null_class], dim=0)
        class_tokens = teacher.cls_embedding(paired_class).view(
            2 * bsz, teacher.cls_token_num, -1
        )
        prefix_tokens = teacher.proj_in(clean_latents[:, :-1, :])
        prefix_tokens = torch.cat([prefix_tokens, prefix_tokens], dim=0)
        x = torch.cat([class_tokens, prefix_tokens], dim=1)

        x = teacher.emb_norm(x)
        for layer in teacher.layers:
            x = layer(x, teacher.freqs_cis)
        x = x[:, -teacher.h * teacher.w :, :]
        x = teacher.norm(x)
        x = x + teacher.pos_for_diff.weight
        return x[:bsz], x[bsz:]

    @staticmethod
    def select_positions(clean_latents, conds, position_indices=None):
        bsz, seq_len, latent_dim = clean_latents.shape
        if position_indices is None:
            positions = torch.arange(seq_len, device=clean_latents.device)
        else:
            positions = position_indices.to(clean_latents.device)
        x0 = clean_latents[:, positions, :].reshape(-1, latent_dim)
        cond = conds[:, positions, :].reshape(-1, conds.shape[-1])
        return x0, cond, positions

    def _teacher_cfg_velocity(self, x_t, t, cond, uncond, guidance_scale):
        with torch.no_grad():
            combined_x = torch.cat([x_t, x_t], dim=0)
            combined_t = torch.cat([t, t], dim=0)
            combined_cond = torch.cat([cond, uncond], dim=0)
            velocity = self.teacher.head.net(
                combined_x,
                combined_t,
                combined_cond,
            ).detach()
            cond_v, uncond_v = velocity.chunk(2, dim=0)
            return uncond_v + guidance_scale.view(-1, 1) * (cond_v - uncond_v)

    def _target_tangent(
        self,
        x_t,
        t,
        cond,
        guidance_scale,
        teacher_velocity,
        warmup_ratio,
    ):
        target_head = self.target_head

        beta = (1.0 - t).to(dtype=x_t.dtype)

        def target_velocity_fn(x_arg, t_arg):
            return target_head(
                x_arg,
                t_arg,
                cond,
                guidance_scale=self._head_guidance_arg(guidance_scale),
            )

        target_velocity, scaled_velocity_tangent = torch.func.jvp(
            target_velocity_fn,
            (x_t, t),
            (beta.view(-1, 1) * teacher_velocity, beta),
        )
        stable_tangent = teacher_velocity - target_velocity
        full_tangent = stable_tangent + scaled_velocity_tangent
        tangent = stable_tangent + warmup_ratio * scaled_velocity_tangent
        if self.prior_weighting == "linear":
            # Linear-flow counterpart of sCM's prior 1 / (sigma_d tan(angle)):
            # tan(angle)=(1-t)/t, so the output-space coefficient changes from
            # (1-t) to t for SphereAR's data-time coordinate. SphereAR's t runs
            # from noise to data, opposite to the sCM data-to-noise time, so the
            # current data-time tangent must be used with a positive correction.
            tangent_coeff = t.view(-1, 1).to(dtype=tangent.dtype)
        elif self.prior_weighting == "none":
            tangent_coeff = (1.0 - t).view(-1, 1).to(dtype=tangent.dtype)
        else:
            raise ValueError(f"Unknown prior weighting mode: {self.prior_weighting}")
        g = tangent_coeff * tangent
        if self.tangent_norm == "normalize":
            g = g / (g.norm(dim=1, keepdim=True) + self.tangent_norm_eps)
        elif self.tangent_norm == "clip":
            g = g.clamp(-self.tangent_clip, self.tangent_clip)
        elif self.tangent_norm == "none":
            pass
        else:
            raise ValueError(f"Unknown tangent norm mode: {self.tangent_norm}")
        return (
            g.detach(),
            target_velocity.detach(),
            full_tangent.detach(),
            tangent_coeff.detach(),
        )

    def scd_loss(
        self,
        class_id,
        clean_latents,
        position_indices=None,
        train_step=0,
        log_metrics=False,
    ):
        bsz, seq_len, latent_dim = clean_latents.shape
        conds, uncond_conds = self.paired_real_prefix_conditions(
            class_id, clean_latents
        )
        x0, cond, positions = self.select_positions(
            clean_latents, conds, position_indices
        )
        _, uncond, _ = self.select_positions(
            clean_latents, uncond_conds, position_indices
        )
        x0 = x0.float()
        noise = torch.randn_like(x0)
        t = self._sample_t(x0.shape[0], x0.device)
        guidance_scale = self._sample_guidance_scale(x0.shape[0], x0.device)
        x_t = (1.0 - t).view(-1, 1) * noise + t.view(-1, 1) * x0

        teacher_velocity = self._teacher_cfg_velocity(
            x_t,
            t,
            cond,
            uncond,
            guidance_scale,
        )
        if self.tangent_warmup_steps > 0:
            warmup_ratio = min(1.0, float(train_step) / float(self.tangent_warmup_steps))
        else:
            warmup_ratio = 1.0
        g, target_velocity, raw_tangent, tangent_coeff = self._target_tangent(
            x_t,
            t,
            cond,
            guidance_scale,
            teacher_velocity,
            warmup_ratio,
        )

        online_velocity, log_weight = self.scm_modules(
            x_t,
            t,
            cond,
            guidance_scale=self._head_guidance_arg(guidance_scale),
            return_log_weight=True,
        )
        diff = online_velocity.float() - target_velocity.float() - g.float()
        mse_sum = diff.pow(2).sum(dim=1)
        loss_per_token = torch.exp(log_weight.float()) * mse_sum / latent_dim - log_weight.float()
        loss = loss_per_token.mean()

        logs = {}
        if log_metrics:
            logs = {
                "scd_loss": loss.detach(),
                "scd_mse": mse_sum.mean().detach() / latent_dim,
                "scd_log_weight": log_weight.detach().float().mean(),
                "scd_t": t.detach().float().mean(),
                "scd_tangent_coeff": tangent_coeff.detach().float().mean(),
                "scd_guidance": guidance_scale.detach().float().mean(),
                "scd_warmup": torch.tensor(warmup_ratio, device=x0.device),
                "scd_g_rms": tensor_rms(g),
                "scd_teacher_v_rms": tensor_rms(teacher_velocity),
                "scd_target_v_rms": tensor_rms(target_velocity),
                "scd_online_v_rms": tensor_rms(online_velocity),
                "scd_raw_tangent_rms": tensor_rms(raw_tangent),
                "scd_num_positions": torch.tensor(float(positions.numel()), device=x0.device),
            }
        return loss, logs

    def forward(
        self,
        images,
        class_id,
        position_indices=None,
        train_step=0,
        log_metrics=False,
    ):
        clean_latents = self.encode_clean_latents(images)
        return self.scd_loss(
            class_id,
            clean_latents,
            position_indices=position_indices,
            train_step=train_step,
            log_metrics=log_metrics,
        )

    @torch.no_grad()
    def generate_latents_autoregressive(
        self,
        class_id,
        cfg_scale=None,
        cfg_schedule=None,
        sampling_steps=1,
        mid_t=0.5,
    ):
        teacher = self.teacher
        head = self.online_head
        cfg_scale = self.cfg_scale if cfg_scale is None else cfg_scale
        bsz = class_id.shape[0]

        teacher.enable_kv_cache(bsz)

        class_tokens = teacher.cls_embedding(class_id).view(
            bsz, teacher.cls_token_num, -1
        )
        last_pred = None
        latents = []
        for pos in range(teacher.h * teacher.w):
            if pos == 0:
                x = teacher.forward_model(class_tokens, 0, teacher.cls_token_num)
            else:
                ar_input = teacher.proj_in(last_pred)
                x = teacher.forward_model(
                    ar_input,
                    pos + teacher.cls_token_num - 1,
                    pos + teacher.cls_token_num,
                )

            cond = x[:, -1:, :] + teacher.pos_for_diff.weight[pos : pos + 1, :]
            cond = cond.view(-1, cond.shape[-1])
            noise = torch.randn(
                bsz,
                teacher.latent_dim,
                device=class_id.device,
                dtype=cond.dtype,
            )
            guidance_scale = self._cfg_at_pos(
                pos,
                cfg_scale=cfg_scale,
                cfg_schedule=cfg_schedule,
            )

            def project_latent(token):
                return teacher.vae.normalize(token.view(bsz, 1, -1)).view(bsz, -1)

            pred = head.sample(
                noise,
                cond,
                guidance_scale=self._head_guidance_arg(
                    torch.tensor(guidance_scale, device=cond.device)
                ),
                sampling_steps=sampling_steps,
                mid_t=mid_t,
                project_fn=project_latent,
            )
            pred = teacher.vae.normalize(pred.view(bsz, 1, -1))
            latents.append(pred)
            last_pred = pred

        return torch.cat(latents, dim=1)

    @torch.no_grad()
    def decode_latents(self, latents):
        return self.teacher.vae.decode(latents)
