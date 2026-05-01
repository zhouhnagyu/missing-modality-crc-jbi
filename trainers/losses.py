import torch
import torch.nn as nn
import torch.nn.functional as F


def _discretize_times(times: torch.Tensor, num_bins: int) -> torch.Tensor:
    times = times.float()
    if times.numel() == 0:
        return torch.empty_like(times, dtype=torch.long)
    if torch.all((times >= 0) & (times < num_bins) & (times == times.round())):
        return times.long()
    quantile_steps = torch.linspace(0.0, 1.0, num_bins + 1, device=times.device)
    boundaries = torch.quantile(times, quantile_steps)[1:-1]
    if boundaries.numel() == 0:
        return torch.zeros_like(times, dtype=torch.long)
    return torch.bucketize(times, boundaries, right=True).long().clamp(0, num_bins - 1)


def cox_nll_loss(hazards: torch.Tensor, times: torch.Tensor,
                 events: torch.Tensor) -> torch.Tensor:
    """Negative log partial likelihood for discrete-time survival."""
    if hazards.ndim != 2:
        raise ValueError("hazards must be shaped as (B, num_time_bins)")

    num_bins = hazards.size(1)
    time_bins = _discretize_times(times.to(hazards.device), num_bins)
    events = events.to(hazards.device).float()

    hazard_probs = torch.sigmoid(hazards).clamp(1.0e-6, 1.0 - 1.0e-6)
    survival_probs = 1.0 - hazard_probs
    log_survival = survival_probs.log()
    cumulative_log_survival = torch.cumsum(log_survival, dim=1)

    sample_index = torch.arange(hazards.size(0), device=hazards.device)
    prev_index = (time_bins - 1).clamp_min(0)
    log_surv_before = torch.where(
        time_bins > 0,
        cumulative_log_survival[sample_index, prev_index],
        torch.zeros_like(time_bins, dtype=hazards.dtype),
    )
    log_hazard = hazard_probs.log()[sample_index, time_bins]
    log_surv_at = cumulative_log_survival[sample_index, time_bins]

    log_likelihood = events * (log_surv_before + log_hazard) + (1.0 - events) * log_surv_at
    return -log_likelihood.mean()


def classification_loss(logits: torch.Tensor, targets: torch.Tensor,
                        ignore_index: int = -1) -> torch.Tensor:
    """Cross-entropy ignoring samples with unknown labels (target == ignore_index)."""
    valid = targets != ignore_index
    if not valid.any():
        return logits.new_tensor(0.0)
    return F.cross_entropy(logits[valid], targets[valid].long())


def distribution_alignment_loss(h_full: torch.Tensor,
                                h_partial: torch.Tensor) -> torch.Tensor:
    """KL divergence between full-modality and partial-modality distributions."""
    if h_full.numel() == 0 or h_partial.numel() == 0:
        device = h_full.device if h_full.numel() else h_partial.device
        return torch.tensor(0.0, device=device)

    mu_full = h_full.mean(dim=0)
    mu_partial = h_partial.mean(dim=0)
    var_full = h_full.var(dim=0, unbiased=False).clamp_min(1.0e-6)
    var_partial = h_partial.var(dim=0, unbiased=False).clamp_min(1.0e-6)

    def _gaussian_kl(mu_p: torch.Tensor, var_p: torch.Tensor,
                     mu_q: torch.Tensor, var_q: torch.Tensor) -> torch.Tensor:
        return 0.5 * (
            torch.log(var_q / var_p)
            + (var_p + (mu_p - mu_q).pow(2)) / var_q
            - 1.0
        ).mean()

    return 0.5 * (
        _gaussian_kl(mu_full, var_full, mu_partial, var_partial)
        + _gaussian_kl(mu_partial, var_partial, mu_full, var_full)
    )


def reconstruction_loss(real_embed: torch.Tensor,
                        prompted_embed: torch.Tensor) -> torch.Tensor:
    """MSE between real and prompted embeddings (teacher forcing)."""
    if real_embed.numel() == 0 or prompted_embed.numel() == 0:
        device = real_embed.device if real_embed.numel() else prompted_embed.device
        return torch.tensor(0.0, device=device)
    return F.mse_loss(prompted_embed, real_embed)


class MMRFLoss(nn.Module):
    """Combined multi-task loss for MMRF training.

    total = surv + lambda_cls * cls + lambda_align * align + lambda_recon * recon

    Args:
        lambda_cls: Weight for classification loss
        lambda_align: Weight for distribution alignment loss
        lambda_recon: Weight for reconstruction loss
    """

    def __init__(self, lambda_cls: float = 0.5, lambda_align: float = 0.1,
                 lambda_recon: float = 0.2) -> None:
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_align = lambda_align
        self.lambda_recon = lambda_recon

    def forward(self, model_output: dict, labels: dict,
                mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns dict with 'total', 'surv', 'cls', 'align', 'recon' losses."""
        hazards = model_output["hazard"]
        surv_loss = cox_nll_loss(
            hazards,
            labels["os_time"].to(hazards.device),
            labels["os_event"].to(hazards.device),
        )

        cls_terms = []
        for task_name, logits in model_output.get("task_logits", {}).items():
            if task_name not in labels:
                continue
            cls_terms.append(
                classification_loss(
                    logits,
                    labels[task_name].to(hazards.device),
                )
            )
        cls_loss = torch.stack(cls_terms).mean() if cls_terms else hazards.new_tensor(0.0)

        mask = mask.to(hazards.device).float()
        full_rows = mask.sum(dim=1) == mask.size(1)
        partial_rows = ~full_rows
        if full_rows.any() and partial_rows.any():
            align_loss = distribution_alignment_loss(
                model_output["h_fused"][full_rows],
                model_output["h_fused"][partial_rows],
            )
        else:
            align_loss = hazards.new_tensor(0.0)

        recon_loss = hazards.new_tensor(0.0)
        real_embeddings = model_output.get("real_embeddings", {})
        prompted_embeddings = model_output.get("prompted_embeddings", {})
        recon_mask = model_output.get("reconstruction_mask")
        for name, real_embed in real_embeddings.items():
            prompted_embed = prompted_embeddings.get(name)
            if prompted_embed is None:
                continue
            if recon_mask is not None and name in recon_mask:
                active_mask = recon_mask[name].to(hazards.device).bool()
                if active_mask.any():
                    recon_loss = recon_loss + reconstruction_loss(
                        real_embed[active_mask],
                        prompted_embed[active_mask],
                    )
            else:
                recon_loss = recon_loss + reconstruction_loss(real_embed, prompted_embed)

        total = (
            surv_loss
            + self.lambda_cls * cls_loss
            + self.lambda_align * align_loss
            + self.lambda_recon * recon_loss
        )
        return {
            "total": total,
            "surv": surv_loss,
            "cls": cls_loss,
            "align": align_loss,
            "recon": recon_loss,
        }

