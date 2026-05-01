import math

import numpy as np
import torch


def _risk_from_hazards(hazards: torch.Tensor) -> np.ndarray:
    if hazards.ndim == 2:
        return torch.sigmoid(hazards).sum(dim=1).detach().cpu().numpy()
    return hazards.detach().cpu().numpy()


def concordance_index(hazards: torch.Tensor, times: torch.Tensor,
                      events: torch.Tensor) -> float:
    """Harrell's C-index for survival prediction.

    Args:
        hazards: (N, num_time_bins) or (N,) predicted risk scores
        times: (N,) survival times
        events: (N,) event indicators (1=event, 0=censored)

    Returns:
        C-index value in [0, 1]
    """
    risk_scores = _risk_from_hazards(hazards)
    times_np = times.detach().cpu().numpy().astype(float)
    events_np = events.detach().cpu().numpy().astype(int)

    try:
        from lifelines.utils import concordance_index as lifelines_c_index

        return float(lifelines_c_index(times_np, -risk_scores, events_np))
    except Exception:
        concordant = 0.0
        permissible = 0.0
        n_samples = len(times_np)
        for i in range(n_samples):
            for j in range(i + 1, n_samples):
                if times_np[i] == times_np[j] and events_np[i] == 0 and events_np[j] == 0:
                    continue
                if events_np[i] == 1 and times_np[i] < times_np[j]:
                    permissible += 1.0
                    if risk_scores[i] > risk_scores[j]:
                        concordant += 1.0
                    elif risk_scores[i] == risk_scores[j]:
                        concordant += 0.5
                elif events_np[j] == 1 and times_np[j] < times_np[i]:
                    permissible += 1.0
                    if risk_scores[j] > risk_scores[i]:
                        concordant += 1.0
                    elif risk_scores[i] == risk_scores[j]:
                        concordant += 0.5
        if permissible == 0:
            return float("nan")
        return float(concordant / permissible)


def time_dependent_auc(hazards: torch.Tensor, times: torch.Tensor,
                       events: torch.Tensor,
                       eval_times: list[float]) -> dict[float, float]:
    """Time-dependent AUC at specific time points.

    Args:
        eval_times: e.g. [1.0, 3.0, 5.0] in years

    Returns:
        {time_point: auc_value}
    """
    risk_scores = _risk_from_hazards(hazards)
    times_np = times.detach().cpu().numpy().astype(float)
    events_np = events.detach().cpu().numpy().astype(bool)
    eval_times_original = [float(time_point) for time_point in eval_times]
    eval_times_model = [
        time_point * 365.25 if times_np.size and np.nanmax(times_np) > 30.0 and time_point <= 10.0 else time_point
        for time_point in eval_times_original
    ]

    try:
        from sklearn.metrics import roc_auc_score
    except Exception:
        return {time_point: float("nan") for time_point in eval_times}

    results: dict[float, float] = {}
    try:
        from sksurv.metrics import cumulative_dynamic_auc
        from sksurv.util import Surv

        survival = Surv.from_arrays(event=events_np, time=times_np)
        auc_values, _ = cumulative_dynamic_auc(survival, survival, risk_scores, eval_times_model)
        for time_point, auc in zip(eval_times_original, auc_values):
            results[float(time_point)] = float(auc)
        return results
    except Exception:
        for time_point_original, time_point_model in zip(eval_times_original, eval_times_model):
            target = ((times_np <= time_point_model) & events_np).astype(int)
            if np.unique(target).size < 2:
                results[float(time_point_original)] = float("nan")
                continue
            results[float(time_point_original)] = float(roc_auc_score(target, risk_scores))
        return results


def calibration_curve(predicted_survival: np.ndarray, actual_times: np.ndarray,
                      actual_events: np.ndarray,
                      time_point: float) -> tuple[np.ndarray, np.ndarray]:
    """Calibration: predicted vs observed survival at a time point.

    Returns:
        (predicted_probs, observed_probs) for calibration plot
    """
    predicted_survival = np.asarray(predicted_survival, dtype=float)
    actual_times = np.asarray(actual_times, dtype=float)
    actual_events = np.asarray(actual_events, dtype=int)
    if actual_times.size and np.nanmax(actual_times) > 30.0 and time_point <= 10.0:
        time_point = time_point * 365.25

    if predicted_survival.size == 0:
        return np.array([]), np.array([])

    bins = np.linspace(0.0, 1.0, 6)
    bin_ids = np.digitize(predicted_survival, bins[1:-1], right=True)
    pred_means: list[float] = []
    obs_means: list[float] = []
    try:
        from lifelines import KaplanMeierFitter
    except Exception:
        KaplanMeierFitter = None

    for group_idx in range(5):
        group = bin_ids == group_idx
        if not np.any(group):
            continue
        pred_means.append(float(predicted_survival[group].mean()))
        if KaplanMeierFitter is None:
            event_before_t = ((actual_times[group] <= time_point) & (actual_events[group] == 1)).mean()
            obs_means.append(float(1.0 - event_before_t))
            continue
        kmf = KaplanMeierFitter()
        kmf.fit(actual_times[group], actual_events[group])
        obs_means.append(float(kmf.predict(time_point)))
    return np.asarray(pred_means), np.asarray(obs_means)


def classification_metrics(logits: torch.Tensor,
                           targets: torch.Tensor) -> dict:
    """Classification metrics ignoring targets == -1.

    Returns:
        {accuracy, auroc, auprc, f1_macro, confusion_matrix}
    """
    valid = targets != -1
    if not valid.any():
        return {
            "accuracy": float("nan"),
            "auroc": float("nan"),
            "auprc": float("nan"),
            "f1_macro": float("nan"),
            "confusion_matrix": np.empty((0, 0), dtype=int),
        }

    logits_np = logits[valid].detach().cpu().numpy()
    targets_np = targets[valid].detach().cpu().numpy().astype(int)
    probs = torch.softmax(logits[valid], dim=1).detach().cpu().numpy()
    preds = probs.argmax(axis=1)

    try:
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            confusion_matrix,
            f1_score,
            roc_auc_score,
        )
    except Exception:
        return {
            "accuracy": float((preds == targets_np).mean()),
            "auroc": float("nan"),
            "auprc": float("nan"),
            "f1_macro": float("nan"),
            "confusion_matrix": np.zeros((logits_np.shape[1], logits_np.shape[1]), dtype=int),
        }

    num_classes = probs.shape[1]
    if num_classes == 2:
        try:
            auroc = float(roc_auc_score(targets_np, probs[:, 1]))
            auprc = float(average_precision_score(targets_np, probs[:, 1]))
        except ValueError:
            auroc = float("nan")
            auprc = float("nan")
    else:
        try:
            auroc = float(roc_auc_score(targets_np, probs, multi_class="ovr", average="macro"))
        except ValueError:
            auroc = float("nan")
        try:
            one_hot = np.eye(num_classes)[targets_np]
            auprc = float(average_precision_score(one_hot, probs, average="macro"))
        except ValueError:
            auprc = float("nan")

    return {
        "accuracy": float(accuracy_score(targets_np, preds)),
        "auroc": auroc,
        "auprc": auprc,
        "f1_macro": float(f1_score(targets_np, preds, average="macro")),
        "confusion_matrix": confusion_matrix(targets_np, preds, labels=list(range(num_classes))),
    }


def log_rank_test(risk_scores: torch.Tensor, times: torch.Tensor,
                  events: torch.Tensor, n_groups: int = 2) -> float:
    """Stratify by predicted risk, return log-rank p-value.

    Args:
        n_groups: Number of risk groups (default 2: high/low by median)

    Returns:
        p-value from log-rank test
    """
    risk_np = _risk_from_hazards(risk_scores if risk_scores.ndim == 2 else risk_scores.unsqueeze(-1))
    times_np = times.detach().cpu().numpy().astype(float)
    events_np = events.detach().cpu().numpy().astype(int)
    if risk_np.size == 0:
        return float("nan")

    if n_groups <= 1:
        return float("nan")

    quantiles = np.linspace(0.0, 1.0, n_groups + 1)[1:-1]
    thresholds = np.quantile(risk_np, quantiles) if quantiles.size else np.array([])
    groups = np.digitize(risk_np, thresholds, right=True)

    try:
        from lifelines.statistics import logrank_test, multivariate_logrank_test

        if n_groups == 2:
            left = groups == 0
            right = groups == 1
            result = logrank_test(
                times_np[left],
                times_np[right],
                event_observed_A=events_np[left],
                event_observed_B=events_np[right],
            )
        else:
            result = multivariate_logrank_test(times_np, groups, events_np)
        return float(result.p_value)
    except Exception:
        if np.unique(groups).size < 2:
            return float("nan")
        try:
            from scipy.stats import kruskal

            samples = [risk_np[groups == idx] for idx in np.unique(groups)]
            return float(kruskal(*samples).pvalue)
        except Exception:
            return float("nan")

