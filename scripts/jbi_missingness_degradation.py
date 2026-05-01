"""Evaluate continuous missing-rate degradation for JBI revision.

This script reuses completed TCGA 5-fold checkpoints and evaluates each model
on the fixed validation folds under random missingness rates from 0% to 90%.
It is intentionally inference-only: no external validation data are used for
training or tuning.

Outputs:
    evaluation/results/jbi_missingness_degradation_fold_metrics.csv
    evaluation/results/jbi_missingness_degradation_summary.csv
    evaluation/results/jbi_missingness_degradation_auc.csv
    manuscript/tables/table_jbi_missingness_degradation_summary.csv
    manuscript/tables/table_jbi_head_to_head_missing_methods.csv
    manuscript/figures/figure_jbi_missingness_degradation_curve.png
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.tcga_dataset import TCGADataset
from evaluation.evaluate import evaluate_model
from models.mmrf import MMRF
from scripts.train import _eligible_training_ids


DEFAULT_VARIANTS = {
    "MMRF proposed": {
        "root": "outputs/ablation/full_model",
        "family": "proposed",
        "description": "Prompt-filled, modality-aware cross-attention with curriculum missingness.",
    },
    "Zero-fill": {
        "root": "outputs/ablation/zero_fill",
        "family": "naive_missing",
        "description": "Same backbone with zero-filled missing embeddings.",
    },
    "Mean-fill": {
        "root": "outputs/ablation/mean_fill",
        "family": "naive_missing",
        "description": "Same backbone with mean-filled missing embeddings.",
    },
    "Concat fusion": {
        "root": "outputs/ablation/concat_fusion",
        "family": "simple_fusion",
        "description": "Prompt completion followed by simple concatenation fusion.",
    },
    "No alignment loss": {
        "root": "outputs/ablation/no_align_loss",
        "family": "alignment_ablation",
        "description": "Full architecture without the auxiliary cross-modal alignment objective.",
    },
    "No reconstruction loss": {
        "root": "outputs/ablation/no_recon_loss",
        "family": "reconstruction_ablation",
        "description": "Full architecture without the auxiliary prompt reconstruction objective.",
    },
    "No prompt": {
        "root": "outputs/ablation/no_prompt",
        "family": "naive_missing",
        "description": "Cross-attention backbone without learned prompts.",
    },
    "Complete-case trained": {
        "root": "outputs/missing_training/full_no_mask",
        "family": "published_complete_case_proxy",
        "description": (
            "Complete-input-trained cross-attention proxy for published multimodal "
            "models that assume all modalities at training time."
        ),
    },
    "MCAT-like complete-case": {
        "root": "outputs/ablation/mcat_like_complete_case",
        "family": "published_complete_case_proxy",
        "description": (
            "Embedding-level pathology/RNA co-attention baseline inspired by MCAT-style "
            "complete-case pathology-omics fusion; not a line-by-line MCAT reproduction."
        ),
    },
    "Random-30 training": {
        "root": "outputs/missing_training/random30",
        "family": "dropout_training_proxy",
        "description": "Cross-attention trained with fixed 30% random modality dropout.",
    },
    "Random-50 training": {
        "root": "outputs/missing_training/random50",
        "family": "dropout_training_proxy",
        "description": "Cross-attention trained with fixed 50% random modality dropout.",
    },
}


def _load_model(config_path: Path, checkpoint_path: Path) -> tuple[MMRF, object]:
    config = OmegaConf.load(config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MMRF(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config


def _checkpoint_paths(root: Path, fold: int) -> tuple[Path, Path] | None:
    fold_dir = root / f"fold_{fold}"
    checkpoint_path = fold_dir / "best_model.pt"
    config_path = fold_dir / "config.yaml"
    if not checkpoint_path.exists() or not config_path.exists():
        return None
    return config_path, checkpoint_path


def _summarize(rows: pd.DataFrame) -> pd.DataFrame:
    summary = (
        rows.groupby(["method", "family", "missing_rate"], dropna=False)
        .agg(
            c_index_mean=("c_index", "mean"),
            c_index_std=("c_index", "std"),
            auc_1yr_mean=("auc_1yr", "mean"),
            auc_3yr_mean=("auc_3yr", "mean"),
            auc_5yr_mean=("auc_5yr", "mean"),
            n_evaluations=("c_index", "count"),
        )
        .reset_index()
    )
    summary["missing_rate_percent"] = (summary["missing_rate"] * 100).round().astype(int)
    summary["c_index_display"] = summary.apply(
        lambda row: f"{row.c_index_mean:.3f} +/- {row.c_index_std:.3f}"
        if pd.notna(row.c_index_std)
        else f"{row.c_index_mean:.3f}",
        axis=1,
    )
    return summary


def _integrated_robustness(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in summary.groupby("method"):
        group = group.sort_values("missing_rate")
        x = group["missing_rate"].to_numpy(dtype=float)
        y = group["c_index_mean"].to_numpy(dtype=float)
        valid = ~(np.isnan(x) | np.isnan(y))
        x = x[valid]
        y = y[valid]
        if len(x) < 2:
            continue
        full = float(y[np.argmin(np.abs(x - 0.0))])
        high = float(y[np.argmin(np.abs(x - 0.9))])
        auc = float(np.trapezoid(y, x) / max(x.max() - x.min(), 1e-8))
        slope = float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else float("nan")
        rows.append({
            "method": method,
            "family": str(group["family"].iloc[0]),
            "c_index_0pct": full,
            "c_index_90pct": high,
            "absolute_drop_0_to_90": full - high,
            "relative_drop_percent": 100.0 * (full - high) / full if full else float("nan"),
            "integrated_c_index_0_to_90": auc,
            "linear_slope_per_missing_fraction": slope,
        })
    return pd.DataFrame(rows).sort_values(
        ["integrated_c_index_0_to_90", "c_index_90pct"],
        ascending=[False, False],
    )


def _make_plot(summary: pd.DataFrame, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [
        "MMRF proposed",
        "Zero-fill",
        "Mean-fill",
        "Concat fusion",
        "Complete-case trained",
        "MCAT-like complete-case",
    ]
    palette = {
        "MMRF proposed": "#1f6f78",
        "Zero-fill": "#b34d4d",
        "Mean-fill": "#7b5ea7",
        "Concat fusion": "#c9842a",
        "Complete-case trained": "#666666",
        "MCAT-like complete-case": "#2f3a8f",
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=220)
    for method in selected:
        group = summary[summary["method"] == method].sort_values("missing_rate")
        if group.empty:
            continue
        x = group["missing_rate"].to_numpy(dtype=float) * 100.0
        y = group["c_index_mean"].to_numpy(dtype=float)
        err = group["c_index_std"].fillna(0.0).to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=2.2, label=method, color=palette.get(method))
        ax.fill_between(x, y - err, y + err, color=palette.get(method), alpha=0.12, linewidth=0)
    ax.set_xlabel("Random missing modality rate (%)")
    ax.set_ylabel("TCGA validation C-index")
    ax.set_title("Performance degradation under increasing random missingness")
    ax.set_xlim(-2, 92)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def _head_to_head_table(robustness_auc: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    evidence_notes = {
        "MMRF proposed": "Primary method.",
        "Zero-fill": "Missing-modality-naive imputation comparator.",
        "Mean-fill": "Missing-modality-naive imputation comparator.",
        "Concat fusion": "Simple-fusion comparator.",
        "No prompt": "Prompt ablation comparator.",
        "No alignment loss": "Alignment-objective ablation for heterogeneous-fusion motivation.",
        "No reconstruction loss": "Reconstruction-objective ablation for prompt-completion motivation.",
        "Complete-case trained": (
            "Proxy for published complete-case multimodal models such as MCAT/PORPOISE "
            "when deployed under test-time missingness; not a line-by-line MCAT reproduction."
        ),
        "MCAT-like complete-case": (
            "Same-split pathology/RNA co-attention proxy inspired by MCAT-style complete-case "
            "multimodal fusion; not a line-by-line reproduction of the original codebase."
        ),
        "Random-30 training": "Fixed modality-dropout training comparator.",
        "Random-50 training": "Fixed modality-dropout training comparator.",
    }
    for _, row in robustness_auc.iterrows():
        method = row["method"]
        full_row = summary[(summary["method"] == method) & (summary["missing_rate"] == 0.0)]
        mid_row = summary[(summary["method"] == method) & (summary["missing_rate"] == 0.5)]
        high_row = summary[(summary["method"] == method) & (summary["missing_rate"] == 0.9)]
        rows.append({
            "method": method,
            "comparison_role": row["family"],
            "c_index_full": float(full_row["c_index_mean"].iloc[0]) if not full_row.empty else math.nan,
            "c_index_50pct_missing": float(mid_row["c_index_mean"].iloc[0]) if not mid_row.empty else math.nan,
            "c_index_90pct_missing": float(high_row["c_index_mean"].iloc[0]) if not high_row.empty else math.nan,
            "drop_0_to_90": float(row["absolute_drop_0_to_90"]),
            "integrated_c_index_0_to_90": float(row["integrated_c_index_0_to_90"]),
            "note": evidence_notes.get(str(method), ""),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default="configs/default.yaml")
    parser.add_argument("--rates", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default=None)
    parser.add_argument("--variants", default="all")
    args = parser.parse_args()

    base_config = OmegaConf.load(args.base_config)
    device = args.device or str(base_config.device)
    rates = [float(token) for token in args.rates.split(",") if token.strip()]
    requested = None if args.variants == "all" else {token.strip() for token in args.variants.split(",")}

    processed_root = Path(base_config.data.processed_dir)
    full_dataset = TCGADataset(processed_root / "tcga")
    eligible_ids = set(_eligible_training_ids(full_dataset, "tcga"))
    splits = json.loads((processed_root / "tcga" / "cv_splits.json").read_text(encoding="utf-8"))

    rows = []
    for method, spec in DEFAULT_VARIANTS.items():
        if requested is not None and method not in requested:
            continue
        root = Path(spec["root"])
        for fold in range(int(base_config.data.cv_folds)):
            paths = _checkpoint_paths(root, fold)
            if paths is None:
                print(f"SKIP {method} fold={fold}: missing checkpoint/config in {root}", flush=True)
                continue
            config_path, checkpoint_path = paths
            model, model_config = _load_model(config_path, checkpoint_path)
            val_ids = [sample_id for sample_id in splits[f"fold_{fold}"]["val"] if sample_id in eligible_ids]
            dataset = TCGADataset(processed_root / "tcga", sample_ids=val_ids)
            for rate in rates:
                n_repeats = 1 if rate == 0 else int(args.repeats)
                for repeat in range(n_repeats):
                    seed = int(base_config.seed) + fold * 1000 + repeat * 97 + int(round(rate * 100))
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    scenario = {
                        "name": f"random_{int(round(rate * 100))}",
                        "mask": "random",
                        "drop_rate": rate,
                        "empty_policy": "keep_one",
                    }
                    metrics = evaluate_model(model, dataset, scenario, model_config, device=device)
                    metrics.update({
                        "method": method,
                        "family": spec["family"],
                        "description": spec["description"],
                        "fold": fold,
                        "missing_rate": rate,
                        "repeat": repeat,
                        "n_val": len(dataset),
                    })
                    rows.append(metrics)
                    print(
                        f"{method} fold={fold} missing={rate:.1f} repeat={repeat} "
                        f"c_index={metrics.get('c_index', float('nan')):.4f}",
                        flush=True,
                    )

    results_dir = Path("evaluation/results")
    tables_dir = Path("manuscript/tables")
    figures_dir = Path("manuscript/figures")
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fold_metrics = pd.DataFrame(rows)
    fold_metrics.to_csv(results_dir / "jbi_missingness_degradation_fold_metrics.csv", index=False)
    summary = _summarize(fold_metrics)
    summary.to_csv(results_dir / "jbi_missingness_degradation_summary.csv", index=False)
    summary.to_csv(tables_dir / "table_jbi_missingness_degradation_summary.csv", index=False)
    robustness_auc = _integrated_robustness(summary)
    robustness_auc.to_csv(results_dir / "jbi_missingness_degradation_auc.csv", index=False)
    head_to_head = _head_to_head_table(robustness_auc, summary)
    head_to_head.to_csv(tables_dir / "table_jbi_head_to_head_missing_methods.csv", index=False)
    _make_plot(summary, figures_dir / "figure_jbi_missingness_degradation_curve.png")


if __name__ == "__main__":
    main()

