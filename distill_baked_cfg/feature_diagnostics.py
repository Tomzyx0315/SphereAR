import math

import torch


FEATURE_METRIC_NAMES = (
    "cond_norm",
    "uncond_norm",
    "null_delta_norm",
    "null_delta_to_cond_ratio",
    "null_delta_to_uncond_ratio",
    "cond_uncond_cosine",
    "fused_norm",
    "fused_delta_norm",
    "fused_delta_to_cond_ratio",
    "cond_fused_cosine",
)


def feature_metric_values(cond, uncond, fused, eps=1e-12):
    """Return scalar feature diagnostics with layout [batch, position]."""
    if cond.shape != uncond.shape or cond.shape != fused.shape:
        raise ValueError(
            "Conditional, null, and fused features must have identical shapes; "
            f"got {tuple(cond.shape)}, {tuple(uncond.shape)}, {tuple(fused.shape)}."
        )
    if cond.ndim != 3:
        raise ValueError(
            f"Expected [batch, position, channel] features, got {tuple(cond.shape)}."
        )

    cond = cond.float()
    uncond = uncond.float()
    fused = fused.float()
    null_delta = uncond - cond
    fused_delta = fused - cond
    cond_norm = cond.norm(dim=-1)
    uncond_norm = uncond.norm(dim=-1)
    fused_norm = fused.norm(dim=-1)
    null_delta_norm = null_delta.norm(dim=-1)
    fused_delta_norm = fused_delta.norm(dim=-1)

    return {
        "cond_norm": cond_norm,
        "uncond_norm": uncond_norm,
        "null_delta_norm": null_delta_norm,
        "null_delta_to_cond_ratio": null_delta_norm / cond_norm.clamp_min(eps),
        "null_delta_to_uncond_ratio": null_delta_norm / uncond_norm.clamp_min(eps),
        "cond_uncond_cosine": torch.nn.functional.cosine_similarity(
            cond, uncond, dim=-1, eps=eps
        ),
        "fused_norm": fused_norm,
        "fused_delta_norm": fused_delta_norm,
        "fused_delta_to_cond_ratio": fused_delta_norm / cond_norm.clamp_min(eps),
        "cond_fused_cosine": torch.nn.functional.cosine_similarity(
            cond, fused, dim=-1, eps=eps
        ),
    }


class PositionMoments:
    """Streaming first and second moments for per-position scalar metrics."""

    def __init__(self, num_positions, device, metric_names=FEATURE_METRIC_NAMES):
        self.num_positions = num_positions
        self.metric_names = tuple(metric_names)
        self.count = torch.zeros(num_positions, device=device, dtype=torch.float64)
        self.sums = {
            name: torch.zeros(num_positions, device=device, dtype=torch.float64)
            for name in self.metric_names
        }
        self.square_sums = {
            name: torch.zeros(num_positions, device=device, dtype=torch.float64)
            for name in self.metric_names
        }

    def update(self, values):
        if set(values) != set(self.metric_names):
            raise ValueError(
                f"Metric keys {sorted(values)} do not match {sorted(self.metric_names)}."
            )
        batch = None
        for name in self.metric_names:
            value = values[name]
            if value.ndim != 2 or value.shape[1] != self.num_positions:
                raise ValueError(
                    f"Metric {name} must have shape [batch, {self.num_positions}], "
                    f"got {tuple(value.shape)}."
                )
            if batch is None:
                batch = value.shape[0]
            elif value.shape[0] != batch:
                raise ValueError("All metrics must use the same batch size.")
            value = value.double()
            if not torch.isfinite(value).all():
                raise ValueError(f"Metric {name} contains non-finite values.")
            self.sums[name].add_(value.sum(dim=0))
            self.square_sums[name].add_(value.square().sum(dim=0))
        self.count.add_(batch)

    def all_reduce_(self, dist_module):
        dist_module.all_reduce(self.count)
        for name in self.metric_names:
            dist_module.all_reduce(self.sums[name])
            dist_module.all_reduce(self.square_sums[name])

    def finalize(self):
        if (self.count <= 0).any():
            raise RuntimeError("Every raster position must have at least one sample.")
        result = {}
        total_count = self.count.sum()
        for name in self.metric_names:
            mean = self.sums[name] / self.count
            variance = self.square_sums[name] / self.count - mean.square()
            global_mean = self.sums[name].sum() / total_count
            global_variance = (
                self.square_sums[name].sum() / total_count - global_mean.square()
            )
            result[name] = {
                "mean": mean,
                "std": variance.clamp_min(0).sqrt(),
                "global_mean": global_mean,
                "global_std": global_variance.clamp_min(0).sqrt(),
            }
        return result


class StreamingPCA:
    """Streaming centered covariance and PCA spectrum for feature vectors."""

    def __init__(self, feature_dim, device):
        self.feature_dim = feature_dim
        self.count = torch.zeros((), device=device, dtype=torch.float64)
        self.sum = torch.zeros(feature_dim, device=device, dtype=torch.float64)
        self.gram = torch.zeros(
            feature_dim, feature_dim, device=device, dtype=torch.float64
        )

    def update(self, values):
        values = values.reshape(-1, self.feature_dim).float()
        if values.numel() == 0:
            return
        if not torch.isfinite(values).all():
            raise ValueError("PCA samples contain non-finite values.")
        self.count.add_(values.shape[0])
        self.sum.add_(values.double().sum(dim=0))
        self.gram.add_((values.transpose(0, 1) @ values).double())

    def all_reduce_(self, dist_module):
        dist_module.all_reduce(self.count)
        dist_module.all_reduce(self.sum)
        dist_module.all_reduce(self.gram)

    def finalize(self):
        count = int(self.count.item())
        if count < 2:
            raise RuntimeError("PCA requires at least two feature samples.")
        covariance = (
            self.gram - torch.outer(self.sum, self.sum) / self.count
        ) / (self.count - 1.0)
        covariance = 0.5 * (covariance + covariance.transpose(0, 1))
        eigenvalues = torch.linalg.eigvalsh(covariance.cpu()).flip(0).clamp_min(0)
        total = eigenvalues.sum()
        explained_ratio = (
            eigenvalues / total if total > 0 else torch.zeros_like(eigenvalues)
        )
        cumulative = explained_ratio.cumsum(dim=0)

        def components_for(threshold):
            if total <= 0:
                return 0
            index = torch.searchsorted(
                cumulative, torch.tensor(threshold, dtype=cumulative.dtype)
            )
            return min(int(index.item()) + 1, self.feature_dim)

        positive = explained_ratio[explained_ratio > 0]
        effective_rank = (
            float(torch.exp(-(positive * positive.log()).sum()))
            if positive.numel()
            else 0.0
        )
        participation_ratio = (
            float(total.square() / eigenvalues.square().sum().clamp_min(1e-30))
            if total > 0
            else 0.0
        )
        return {
            "count": count,
            "eigenvalues": eigenvalues,
            "explained_variance_ratio": explained_ratio,
            "cumulative_explained_variance": cumulative,
            "components_90": components_for(0.90),
            "components_95": components_for(0.95),
            "components_99": components_for(0.99),
            "effective_rank": effective_rank,
            "participation_ratio": participation_ratio,
            "total_variance": float(total),
        }


def evenly_spaced_positions(seq_len, sample_size, device):
    if sample_size <= 0 or sample_size >= seq_len:
        return torch.arange(seq_len, device=device, dtype=torch.long)
    positions = torch.linspace(0, seq_len - 1, sample_size, device=device)
    return positions.round().long().unique(sorted=True)


def region_means(values):
    """Summarize a per-position tensor using the project's raster thirds."""
    seq_len = values.numel()
    third = max(1, seq_len // 3)
    regions = {
        "early": values[:third],
        "middle": values[third : 2 * third],
        "late": values[2 * third :],
    }
    return {name: float(region.mean()) for name, region in regions.items()}


def tensor_tree_to_python(value):
    if torch.is_tensor(value):
        if value.ndim == 0:
            return value.item()
        return value.tolist()
    if isinstance(value, dict):
        return {key: tensor_tree_to_python(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [tensor_tree_to_python(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Cannot serialize non-finite diagnostic value.")
    return value
