"""Systematic WSI attention evidence from out-of-fold TCGA predictions.

This script quantifies whether patch attention is diffuse or concentrated, and
whether attention concentration differs between high- and low-risk patients.
It complements individual patch-attention heatmap examples with cohort-level
statistics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.stats import mannwhitneyu, spearmanr
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.tcga_dataset import TCGADataset
from evaluation.evaluate import _resolve_mask
from scripts.robust_interpretability import _load_fold_model, _risk_from_output


def _move_to_device(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _unpack_batch(batch: tuple) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor], list[str], torch.Tensor | None]:
    features, mask, labels, sample_ids = batch
    padding_mask = None
    if isinstance(features, dict):
        padding_mask = features.pop("path_padding_mask", None)
    return features, mask, labels, sample_ids, padding_mask


def _attention_metrics(weights: np.ndarray) -> dict[str, float]:
    weights = np.asarray(weights, dtype=float)
    weights = weights[np.isfinite(weights)]
    weights = weights[weights >= 0]
    if weights.size == 0:
        return {}
    total = weights.sum()
    if total <= 0:
        weights = np.full_like(weights, 1.0 / len(weights))
    else:
        weights = weights / total
    n = len(weights)
    sorted_w = np.sort(weights)
    entropy = -float(np.sum(weights * np.log(weights + 1e-12)))
    normalized_entropy = entropy / max(np.log(n), 1e-12)
    effective_patch_count = float(np.exp(entropy))
    cumulative_index = np.arange(1, n + 1)
    gini = float((2 * np.sum(cumulative_index * sorted_w) / n) - (n + 1) / n)

    def top_mass(frac: float) -> float:
        k = max(1, int(np.ceil(n * frac)))
        return float(sorted_w[-k:].sum())

    return {
        "n_patches": int(n),
        "max_attention": float(weights.max()),
        "mean_attention": float(weights.mean()),
        "top1pct_attention_mass": top_mass(0.01),
        "top5pct_attention_mass": top_mass(0.05),
        "top10pct_attention_mass": top_mass(0.10),
        "attention_entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "attention_concentration": 1.0 - normalized_entropy,
        "effective_patch_count": effective_patch_count,
        "effective_patch_fraction": effective_patch_count / n,
        "attention_gini": gini,
    }


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    greater = 0
    less = 0
    for value in x:
        greater += int(np.sum(value > y))
        less += int(np.sum(value < y))
    return float((greater - less) / (x.size * y.size))


def _extract_wsi_attention_metrics(config, checkpoint_dir: Path, processed_dir: Path, device: torch.device, batch_size: int) -> pd.DataFrame:
    splits = json.loads((processed_dir / "cv_splits.json").read_text(encoding="utf-8"))
    scenario = {"name": "full", "mask": [1, 1, 0, 1]}
    rows: list[dict[str, Any]] = []

    for fold in range(int(config.data.cv_folds)):
        model = _load_fold_model(config, fold, checkpoint_dir, device)
        dataset = TCGADataset(processed_dir, sample_ids=splits[f"fold_{fold}"]["val"])
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)

        with torch.no_grad():
            for batch in loader:
                features, real_mask, labels, sample_ids, padding_mask = _unpack_batch(batch)
                features = _move_to_device(features, device)
                real_mask = real_mask.to(device).float()
                labels = _move_to_device(labels, device)
                padding_mask = padding_mask.to(device) if padding_mask is not None else None
                effective_mask = _resolve_mask(real_mask, scenario)
                output = model(features, effective_mask, padding_mask=padding_mask, available_mask=real_mask)
                risk = _risk_from_output(output).detach().cpu().numpy()
                patch_weights = model.encoders["path"].last_attention_weights.detach().cpu().numpy()

                for row_idx, sample_id in enumerate(sample_ids):
                    valid_n = int((~padding_mask[row_idx]).sum().detach().cpu()) if padding_mask is not None else patch_weights.shape[1]
                    weights = patch_weights[row_idx, :valid_n]
                    metrics = _attention_metrics(weights)
                    if not metrics:
                        continue
                    metrics.update(
                        {
                            "sample_id": sample_id,
                            "fold": fold,
                            "risk": float(risk[row_idx]),
                            "os_time": float(labels["os_time"][row_idx].detach().cpu()),
                            "os_event": int(labels["os_event"][row_idx].detach().cpu()),
                        }
                    )
                    rows.append(metrics)
    return pd.DataFrame(rows)


def _summarize_groups(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    median_risk = float(metrics["risk"].median())
    metrics = metrics.copy()
    metrics["risk_group"] = np.where(metrics["risk"] > median_risk, "High risk", "Low risk")

    metric_cols = [
        "attention_concentration",
        "normalized_entropy",
        "attention_gini",
        "top1pct_attention_mass",
        "top5pct_attention_mass",
        "top10pct_attention_mass",
        "effective_patch_fraction",
        "max_attention",
        "n_patches",
    ]
    group_rows = []
    test_rows = []
    corr_rows = []
    for col in metric_cols:
        for group, sub in metrics.groupby("risk_group"):
            group_rows.append(
                {
                    "metric": col,
                    "risk_group": group,
                    "n": len(sub),
                    "mean": float(sub[col].mean()),
                    "std": float(sub[col].std()),
                    "median": float(sub[col].median()),
                    "iqr": float(sub[col].quantile(0.75) - sub[col].quantile(0.25)),
                }
            )
        high = metrics.loc[metrics["risk_group"] == "High risk", col].to_numpy(dtype=float)
        low = metrics.loc[metrics["risk_group"] == "Low risk", col].to_numpy(dtype=float)
        try:
            _, pval = mannwhitneyu(high, low, alternative="two-sided")
        except ValueError:
            pval = float("nan")
        test_rows.append(
            {
                "metric": col,
                "high_median": float(np.nanmedian(high)),
                "low_median": float(np.nanmedian(low)),
                "median_delta_high_minus_low": float(np.nanmedian(high) - np.nanmedian(low)),
                "mannwhitney_p": float(pval),
                "cliffs_delta_high_vs_low": _cliffs_delta(high, low),
            }
        )
        try:
            rho, pval = spearmanr(metrics["risk"].to_numpy(dtype=float), metrics[col].to_numpy(dtype=float), nan_policy="omit")
        except Exception:
            rho, pval = float("nan"), float("nan")
        corr_rows.append(
            {
                "metric": col,
                "spearman_rho_with_risk": float(rho),
                "spearman_p": float(pval),
            }
        )
    return metrics, pd.DataFrame(group_rows), pd.DataFrame(test_rows), pd.DataFrame(corr_rows)


def _plot_figure(metrics: pd.DataFrame, tests: pd.DataFrame, correlations: pd.DataFrame, save_png: Path, save_pdf: Path) -> None:
    fig = plt.figure(figsize=(13, 9), dpi=220)
    grid = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)

    colors = {"Low risk": "#4F6F52", "High risk": "#B26A2C"}
    metric = "attention_concentration"

    ax = fig.add_subplot(grid[0, 0])
    data = [metrics.loc[metrics["risk_group"] == group, metric].to_numpy(dtype=float) for group in ["Low risk", "High risk"]]
    parts = ax.violinplot(data, showmeans=False, showextrema=False)
    for body, color in zip(parts["bodies"], [colors["Low risk"], colors["High risk"]]):
        body.set_facecolor(color)
        body.set_alpha(0.75)
    ax.boxplot(data, widths=0.18, patch_artist=True, boxprops=dict(facecolor="white", alpha=0.85), medianprops=dict(color="#222222"))
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Low risk", "High risk"])
    ax.set_ylabel("Attention concentration\n(1 - normalized entropy)")
    row = tests.loc[tests["metric"] == metric].iloc[0]
    ax.set_title(f"A. Attention concentration by risk group\nMann-Whitney p={row['mannwhitney_p']:.3g}", loc="left", fontsize=11, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(grid[0, 1])
    ax.scatter(metrics["risk"], metrics[metric], s=14, color="#496A81", alpha=0.55)
    x = metrics["risk"].to_numpy(dtype=float)
    y = metrics[metric].to_numpy(dtype=float)
    if np.isfinite(x).all() and np.isfinite(y).all():
        coef = np.polyfit(x, y, 1)
        xx = np.linspace(x.min(), x.max(), 100)
        ax.plot(xx, coef[0] * xx + coef[1], color="#9D4E3A", lw=1.8)
    corr = correlations.loc[correlations["metric"] == metric].iloc[0]
    ax.set_xlabel("Out-of-fold model risk")
    ax.set_ylabel("Attention concentration")
    ax.set_title(f"B. Risk-attention association\nSpearman rho={corr['spearman_rho_with_risk']:.3f}", loc="left", fontsize=11, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.18)

    ax = fig.add_subplot(grid[1, 0])
    top_metric = "top1pct_attention_mass"
    data = [metrics.loc[metrics["risk_group"] == group, top_metric].to_numpy(dtype=float) for group in ["Low risk", "High risk"]]
    ax.boxplot(data, labels=["Low risk", "High risk"], patch_artist=True, boxprops=dict(facecolor="#E7DCC7"), medianprops=dict(color="#222222"))
    for idx, arr in enumerate(data, start=1):
        rng = np.random.default_rng(idx)
        ax.scatter(rng.normal(idx, 0.035, size=len(arr)), arr, s=7, alpha=0.25, color=["#4F6F52", "#B26A2C"][idx - 1])
    row = tests.loc[tests["metric"] == top_metric].iloc[0]
    ax.set_ylabel("Top 1% attention mass")
    ax.set_title(f"C. Top-attention patch mass\nMann-Whitney p={row['mannwhitney_p']:.3g}", loc="left", fontsize=11, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(grid[1, 1])
    plot_corr = correlations.copy()
    label_map = {
        "attention_concentration": "Concentration",
        "normalized_entropy": "Entropy",
        "attention_gini": "Gini",
        "top1pct_attention_mass": "Top 1%",
        "top5pct_attention_mass": "Top 5%",
        "top10pct_attention_mass": "Top 10%",
        "effective_patch_fraction": "Effective fraction",
        "max_attention": "Max attention",
        "n_patches": "Patch count",
    }
    plot_corr["label"] = plot_corr["metric"].map(label_map)
    plot_corr = plot_corr.sort_values("spearman_rho_with_risk")
    bar_colors = np.where(plot_corr["spearman_rho_with_risk"] >= 0, "#B26A2C", "#496A81")
    ax.barh(plot_corr["label"], plot_corr["spearman_rho_with_risk"], color=bar_colors, alpha=0.9)
    ax.axvline(0, color="#222222", lw=1)
    ax.set_xlabel("Spearman rho with risk")
    ax.set_title("D. Attention metric correlations with risk", loc="left", fontsize=11, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.18)

    fig.suptitle("Figure 7. Systematic WSI patch-attention evidence in TCGA out-of-fold predictions", fontsize=14, weight="bold")
    fig.savefig(save_png, dpi=300, bbox_inches="tight")
    fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint_dir", type=str, default="outputs")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    config = OmegaConf.load(PROJECT_ROOT / args.config)
    device = torch.device("cuda" if str(config.device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    processed_dir = PROJECT_ROOT / str(config.data.processed_dir) / "tcga"
    checkpoint_dir = PROJECT_ROOT / args.checkpoint_dir
    results_dir = PROJECT_ROOT / "interpretability" / "results" / "tcga_oof" / "wsi_attention"
    tables_dir = PROJECT_ROOT / "manuscript" / "tables"
    figures_dir = PROJECT_ROOT / "manuscript" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / "wsi_attention_metrics.csv"
    if args.reuse and metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
    else:
        metrics = _extract_wsi_attention_metrics(config, checkpoint_dir, processed_dir, device, args.batch_size)
        metrics.to_csv(metrics_path, index=False)

    metrics, group_summary, group_tests, correlations = _summarize_groups(metrics)
    metrics.to_csv(metrics_path, index=False)
    group_summary.to_csv(results_dir / "wsi_attention_group_summary.csv", index=False)
    group_tests.to_csv(results_dir / "wsi_attention_group_tests.csv", index=False)
    correlations.to_csv(results_dir / "wsi_attention_risk_correlations.csv", index=False)

    group_summary.to_csv(tables_dir / "table_wsi_attention_group_summary.csv", index=False)
    group_tests.to_csv(tables_dir / "table_wsi_attention_group_tests.csv", index=False)
    correlations.to_csv(tables_dir / "table_wsi_attention_risk_correlations.csv", index=False)
    for name, df in [
        ("table_wsi_attention_group_summary", group_summary),
        ("table_wsi_attention_group_tests", group_tests),
        ("table_wsi_attention_risk_correlations", correlations),
    ]:
        (tables_dir / f"{name}.tex").write_text(df.to_latex(index=False, float_format="%.4g"), encoding="utf-8")

    _plot_figure(
        metrics,
        group_tests,
        correlations,
        figures_dir / "figure_7_wsi_attention_evidence.png",
        figures_dir / "figure_7_wsi_attention_evidence.pdf",
    )

    print("Group tests:")
    print(group_tests.to_string(index=False))
    print("\nRisk correlations:")
    print(correlations.to_string(index=False))
    print(f"\nWrote WSI attention outputs to {results_dir}")


if __name__ == "__main__":
    main()

