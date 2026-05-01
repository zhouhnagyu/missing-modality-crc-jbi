"""Enhanced calibration analysis for TCGA risk scores.

Produces horizon-specific calibration summaries for the model-risk-only and
clinical+model-risk strategies using cross-fold probability calibration.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


METHODS = {
    "model_risk": "Model risk",
    "combined_risk": "Clinical + model risk",
}


def _make_time_binary(df: pd.DataFrame, horizon_days: float) -> pd.DataFrame:
    out = df.copy()
    is_case = (out["os_event"].astype(int) == 1) & (out["os_time"].astype(float) <= horizon_days)
    is_control = out["os_time"].astype(float) > horizon_days
    eligible = is_case | is_control
    out = out.loc[eligible].copy()
    out["event_by_horizon"] = is_case.loc[eligible].astype(int)
    return out


def _cross_fold_calibrate(df: pd.DataFrame, risk_col: str) -> np.ndarray:
    probs = np.full(len(df), np.nan, dtype=float)
    for fold in sorted(df["fold"].unique()):
        train = df["fold"] != fold
        val = df["fold"] == fold
        train_y = df.loc[train, "event_by_horizon"].to_numpy(dtype=int)
        if np.unique(train_y).size < 2:
            continue
        train_x = df.loc[train, [risk_col]].to_numpy(dtype=float)
        val_x = df.loc[val, [risk_col]].to_numpy(dtype=float)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="lbfgs", max_iter=1000, C=1.0),
        )
        model.fit(train_x, train_y)
        probs[val.to_numpy()] = model.predict_proba(val_x)[:, 1]
    return probs


def _safe_logit(prob: np.ndarray) -> np.ndarray:
    clipped = np.clip(prob, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((y_true.astype(float) - probs.astype(float)) ** 2))


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(probs, bins[1:-1], right=False)
    total = len(probs)
    err = 0.0
    for bin_idx in range(n_bins):
        mask = idx == bin_idx
        if not np.any(mask):
            continue
        frac = mask.mean()
        pred = probs[mask].mean()
        obs = y_true[mask].mean()
        err += frac * abs(pred - obs)
    return float(err)


def _calibration_stats(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    logit = _safe_logit(probs).reshape(-1, 1)
    lr = LogisticRegression(solver="lbfgs", max_iter=1000)
    lr.fit(logit, y_true)
    intercept = float(lr.intercept_[0])
    slope = float(lr.coef_[0, 0])
    ols = LinearRegression().fit(probs.reshape(-1, 1), y_true.astype(float))
    return {
        "brier_score": _brier(y_true, probs),
        "ece": _ece(y_true, probs, n_bins=10),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "mean_predicted_risk": float(probs.mean()),
        "observed_event_rate": float(y_true.mean()),
        "ols_slope": float(ols.coef_[0]),
        "ols_intercept": float(ols.intercept_),
    }


def _bin_table(df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    work = df.copy()
    work["bin"] = pd.qcut(work["prob"], q=min(n_bins, work["prob"].nunique()), duplicates="drop")
    rows = []
    for bin_idx, (_, sub) in enumerate(work.groupby("bin", observed=False)):
        rows.append(
            {
                "bin": int(bin_idx),
                "n_bin": int(len(sub)),
                "predicted_risk_mean": float(sub["prob"].mean()),
                "observed_event_rate": float(sub["event_by_horizon"].mean()),
                "predicted_risk_min": float(sub["prob"].min()),
                "predicted_risk_max": float(sub["prob"].max()),
            }
        )
    return pd.DataFrame(rows)


def _plot(curves: pd.DataFrame, save_png: Path, save_pdf: Path) -> None:
    methods = [METHODS["model_risk"], METHODS["combined_risk"]]
    horizons = sorted(curves["horizon_years"].unique())
    fig, axes = plt.subplots(len(methods), len(horizons), figsize=(5.1 * len(horizons), 4.6 * len(methods)), dpi=220)
    colors = {"Model risk": "#496A81", "Clinical + model risk": "#B26A2C"}
    for i, method in enumerate(methods):
        for j, horizon in enumerate(horizons):
            ax = axes[i, j] if len(methods) > 1 else axes[j]
            sub = curves.loc[(curves["method"] == method) & (curves["horizon_years"] == horizon)].sort_values("predicted_risk_mean")
            ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1.0)
            ax.plot(
                sub["predicted_risk_mean"],
                sub["observed_event_rate"],
                marker="o",
                color=colors[method],
                linewidth=1.8,
                markersize=4.5,
            )
            summary = sub.iloc[0]
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.grid(alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(
                f"{method}, {horizon:g}-year\nBrier={summary['brier_score']:.3f}, slope={summary['calibration_slope']:.2f}",
                fontsize=10.5,
                weight="bold",
            )
            if i == len(methods) - 1:
                ax.set_xlabel("Predicted risk")
            if j == 0:
                ax.set_ylabel("Observed event rate")
    fig.suptitle("Enhanced TCGA horizon-specific calibration", fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_png, dpi=300, bbox_inches="tight")
    fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    tables_dir = PROJECT_ROOT / "manuscript" / "tables"
    figures_dir = PROJECT_ROOT / "manuscript" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(results_dir / "tcga_clinical_incremental_predictions.csv")
    horizons = [1.0, 3.0, 5.0]

    summary_rows = []
    bin_rows = []
    for horizon in horizons:
        horizon_df = _make_time_binary(base, horizon * 365.25)
        for risk_col, label in METHODS.items():
            probs = _cross_fold_calibrate(horizon_df, risk_col)
            valid = np.isfinite(probs)
            work = horizon_df.loc[valid, ["sample_id", "fold", "os_time", "os_event", "event_by_horizon"]].copy()
            work["prob"] = probs[valid]
            y_true = work["event_by_horizon"].to_numpy(dtype=int)
            stats = _calibration_stats(y_true, work["prob"].to_numpy(dtype=float))
            stats.update(
                {
                    "horizon_years": horizon,
                    "method": label,
                    "n_evaluable": int(len(work)),
                    "n_events_by_horizon": int(y_true.sum()),
                }
            )
            summary_rows.append(stats)
            bins = _bin_table(work, n_bins=10)
            bins.insert(0, "method", label)
            bins.insert(0, "horizon_years", horizon)
            for key in ["brier_score", "ece", "calibration_intercept", "calibration_slope"]:
                bins[key] = stats[key]
            bin_rows.append(bins)

    summary_df = pd.DataFrame(summary_rows)
    bins_df = pd.concat(bin_rows, ignore_index=True)

    summary_df.to_csv(results_dir / "tcga_enhanced_calibration_summary.csv", index=False)
    bins_df.to_csv(results_dir / "tcga_enhanced_calibration_bins.csv", index=False)

    table = summary_df.copy()
    for col in [
        "brier_score",
        "ece",
        "calibration_intercept",
        "calibration_slope",
        "mean_predicted_risk",
        "observed_event_rate",
        "ols_slope",
        "ols_intercept",
    ]:
        table[col] = table[col].map(lambda v: f"{v:.3f}")
    table.to_csv(tables_dir / "table_calibration_enhanced.csv", index=False)
    (tables_dir / "table_calibration_enhanced.tex").write_text(table.to_latex(index=False), encoding="utf-8")

    bins_df.to_csv(tables_dir / "table_calibration_bins.csv", index=False)
    (tables_dir / "table_calibration_bins.tex").write_text(
        bins_df.to_latex(index=False, float_format="%.4g"),
        encoding="utf-8",
    )

    _plot(
        bins_df,
        figures_dir / "figure_12_enhanced_calibration.png",
        figures_dir / "figure_12_enhanced_calibration.pdf",
    )

    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

