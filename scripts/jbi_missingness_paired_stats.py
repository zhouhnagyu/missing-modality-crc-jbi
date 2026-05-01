"""Paired statistical tests for JBI missingness-degradation comparisons.

The degradation experiment evaluates every method on the same TCGA validation
folds and the same random missingness rates. This script converts the
fold/repeat-level output into fold-level robustness summaries, then compares the
proposed method against each baseline using paired tests across the five folds.

Outputs:
    evaluation/results/jbi_missingness_paired_stats.csv
    manuscript/tables/table_jbi_missingness_paired_stats.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon


RESULTS = Path("evaluation/results")
TABLES = Path("manuscript/tables")
REFERENCE_METHOD = "MMRF proposed"


def _bh_fdr(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    out = np.full_like(values, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return [float("nan") for _ in p_values]
    p = values[valid]
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    tmp = np.empty_like(adjusted)
    tmp[order] = adjusted
    out[valid] = tmp
    return [float(v) if np.isfinite(v) else float("nan") for v in out]


def _fold_level_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per method/fold with curve-integrated robustness metrics."""
    rows: list[dict] = []
    for (method, family, fold), group in df.groupby(["method", "family", "fold"], dropna=False):
        by_rate = (
            group.groupby("missing_rate", dropna=False)["c_index"]
            .mean()
            .reset_index()
            .sort_values("missing_rate")
        )
        x = by_rate["missing_rate"].to_numpy(dtype=float)
        y = by_rate["c_index"].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        x = x[valid]
        y = y[valid]
        if len(x) < 2:
            continue
        full = float(y[np.argmin(np.abs(x - 0.0))])
        mid = float(y[np.argmin(np.abs(x - 0.5))])
        high = float(y[np.argmin(np.abs(x - 0.9))])
        integrated = float(np.trapezoid(y, x) / max(float(x.max() - x.min()), 1.0e-8))
        rows.append(
            {
                "method": method,
                "family": family,
                "fold": int(fold),
                "c_index_full": full,
                "c_index_50pct_missing": mid,
                "c_index_90pct_missing": high,
                "drop_0_to_90": full - high,
                "integrated_c_index_0_to_90": integrated,
            }
        )
    return pd.DataFrame(rows)


def _paired_rows(fold_summary: pd.DataFrame) -> pd.DataFrame:
    metric_specs = [
        ("integrated_c_index_0_to_90", "Integrated C-index 0%-90%"),
        ("c_index_90pct_missing", "C-index at 90% missingness"),
        ("drop_0_to_90", "Drop from 0% to 90%"),
        ("c_index_full", "Full-input C-index"),
    ]
    rows: list[dict] = []
    ref = fold_summary[fold_summary["method"] == REFERENCE_METHOD]
    for method in sorted(set(fold_summary["method"]) - {REFERENCE_METHOD}):
        cur = fold_summary[fold_summary["method"] == method]
        merged = ref.merge(cur, on="fold", suffixes=("_ref", "_baseline"))
        if len(merged) < 3:
            continue
        family = cur["family"].iloc[0]
        for metric, label in metric_specs:
            ref_values = merged[f"{metric}_ref"].to_numpy(dtype=float)
            baseline_values = merged[f"{metric}_baseline"].to_numpy(dtype=float)
            delta = ref_values - baseline_values
            valid = np.isfinite(delta) & np.isfinite(ref_values) & np.isfinite(baseline_values)
            ref_values = ref_values[valid]
            baseline_values = baseline_values[valid]
            delta = delta[valid]
            if len(delta) < 3:
                continue
            try:
                paired_t_p = float(ttest_rel(ref_values, baseline_values).pvalue)
            except Exception:
                paired_t_p = float("nan")
            try:
                wilcoxon_p = float(wilcoxon(delta).pvalue)
            except Exception:
                wilcoxon_p = float("nan")
            rows.append(
                {
                    "comparison": f"{REFERENCE_METHOD} vs {method}",
                    "baseline_method": method,
                    "baseline_family": family,
                    "metric": label,
                    "reference_mean": float(np.mean(ref_values)),
                    "baseline_mean": float(np.mean(baseline_values)),
                    "mean_delta_reference_minus_baseline": float(np.mean(delta)),
                    "delta_std": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
                    "n_folds": int(len(delta)),
                    "paired_t_p": paired_t_p,
                    "wilcoxon_p": wilcoxon_p,
                }
            )
    stats = pd.DataFrame(rows)
    if stats.empty:
        return stats
    stats["paired_t_fdr_bh"] = np.nan
    for metric, group in stats.groupby("metric"):
        fdrs = _bh_fdr(group["paired_t_p"].tolist())
        stats.loc[group.index, "paired_t_fdr_bh"] = fdrs
    stats["interpretation"] = np.where(
        stats["paired_t_fdr_bh"] < 0.05,
        "FDR-significant paired difference",
        "Not FDR-significant",
    )
    return stats


def _compact_table(stats: pd.DataFrame) -> pd.DataFrame:
    keep_metrics = ["Integrated C-index 0%-90%", "C-index at 90% missingness"]
    compact = stats[stats["metric"].isin(keep_metrics)].copy()
    compact = compact.sort_values(["metric", "mean_delta_reference_minus_baseline"], ascending=[True, False])
    compact["reference_mean"] = compact["reference_mean"].map(lambda x: f"{x:.3f}")
    compact["baseline_mean"] = compact["baseline_mean"].map(lambda x: f"{x:.3f}")
    compact["mean_delta_reference_minus_baseline"] = compact["mean_delta_reference_minus_baseline"].map(lambda x: f"{x:.3f}")
    compact["paired_t_p"] = compact["paired_t_p"].map(lambda x: f"{x:.4f}" if np.isfinite(x) else "")
    compact["paired_t_fdr_bh"] = compact["paired_t_fdr_bh"].map(lambda x: f"{x:.4f}" if np.isfinite(x) else "")
    return compact[
        [
            "metric",
            "baseline_method",
            "baseline_family",
            "reference_mean",
            "baseline_mean",
            "mean_delta_reference_minus_baseline",
            "paired_t_p",
            "paired_t_fdr_bh",
            "interpretation",
        ]
    ]


def main() -> None:
    input_path = RESULTS / "jbi_missingness_degradation_fold_metrics.csv"
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    df = pd.read_csv(input_path)
    fold_summary = _fold_level_summary(df)
    stats = _paired_rows(fold_summary)
    compact = _compact_table(stats)

    RESULTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    fold_summary.to_csv(RESULTS / "jbi_missingness_fold_level_summary.csv", index=False)
    stats.to_csv(RESULTS / "jbi_missingness_paired_stats.csv", index=False)
    compact.to_csv(TABLES / "table_jbi_missingness_paired_stats.csv", index=False)

    print("Fold-level rows:", len(fold_summary))
    print("Paired-test rows:", len(stats))
    print(compact.to_string(index=False))


if __name__ == "__main__":
    main()

