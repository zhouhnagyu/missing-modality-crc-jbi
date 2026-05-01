"""Decision-curve analysis for TCGA out-of-fold risk scores.

The script evaluates clinical net benefit for time-specific OS risk prediction.
Risk scores are converted to probabilities by cross-fold Platt calibration:
for each held-out fold, the calibrator is fit on the other folds only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


METHODS = {
    "clinical_risk": "Clinical Cox",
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


def _net_benefit(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> float:
    valid = np.isfinite(probs)
    y = y_true[valid].astype(int)
    p = probs[valid]
    if y.size == 0:
        return float("nan")
    pred = p >= threshold
    tp = np.sum(pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    n = y.size
    return float(tp / n - fp / n * (threshold / (1.0 - threshold)))


def _decision_curves(df: pd.DataFrame, thresholds: np.ndarray, horizon_years: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    prob_table = df[["sample_id", "fold", "os_time", "os_event", "event_by_horizon"]].copy()
    for risk_col, label in METHODS.items():
        probs = _cross_fold_calibrate(df, risk_col)
        prob_table[f"{risk_col}_prob"] = probs
        for threshold in thresholds:
            rows.append(
                {
                    "horizon_years": horizon_years,
                    "method": label,
                    "threshold": float(threshold),
                    "net_benefit": _net_benefit(df["event_by_horizon"].to_numpy(), probs, float(threshold)),
                    "n_evaluable": int(np.isfinite(probs).sum()),
                    "prevalence": float(df["event_by_horizon"].mean()),
                }
            )

    y = df["event_by_horizon"].to_numpy(dtype=int)
    prevalence = float(y.mean())
    for threshold in thresholds:
        treat_all = prevalence - (1.0 - prevalence) * (threshold / (1.0 - threshold))
        rows.append(
            {
                "horizon_years": horizon_years,
                "method": "Treat all",
                "threshold": float(threshold),
                "net_benefit": float(treat_all),
                "n_evaluable": int(len(df)),
                "prevalence": prevalence,
            }
        )
        rows.append(
            {
                "horizon_years": horizon_years,
                "method": "Treat none",
                "threshold": float(threshold),
                "net_benefit": 0.0,
                "n_evaluable": int(len(df)),
                "prevalence": prevalence,
            }
        )
    return pd.DataFrame(rows), prob_table


def _summarize_curves(curves: pd.DataFrame, selected_thresholds: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_rows = []
    integrated_rows = []
    model_methods = list(METHODS.values())
    for (horizon, method), sub in curves.groupby(["horizon_years", "method"]):
        sub = sub.sort_values("threshold")
        if method in model_methods:
            integrated_rows.append(
                {
                    "horizon_years": horizon,
                    "method": method,
                    "mean_net_benefit": float(sub["net_benefit"].mean()),
                    "integrated_net_benefit": float(np.trapezoid(sub["net_benefit"], sub["threshold"])),
                }
            )
        for threshold in selected_thresholds:
            nearest = sub.iloc[(sub["threshold"] - threshold).abs().argsort()[:1]].iloc[0]
            selected_rows.append(
                {
                    "horizon_years": horizon,
                    "method": method,
                    "threshold": float(nearest["threshold"]),
                    "net_benefit": float(nearest["net_benefit"]),
                    "n_evaluable": int(nearest["n_evaluable"]),
                    "prevalence": float(nearest["prevalence"]),
                }
            )
    return pd.DataFrame(selected_rows), pd.DataFrame(integrated_rows)


def _plot(curves: pd.DataFrame, save_png: Path, save_pdf: Path) -> None:
    horizons = sorted(curves["horizon_years"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(6.5 * len(horizons), 5.2), dpi=220, sharey=True)
    if len(horizons) == 1:
        axes = [axes]
    colors = {
        "Clinical Cox": "#8A5A44",
        "Model risk": "#496A81",
        "Clinical + model risk": "#B26A2C",
        "Treat all": "#777777",
        "Treat none": "#222222",
    }
    linestyles = {
        "Clinical Cox": "-",
        "Model risk": "-",
        "Clinical + model risk": "-",
        "Treat all": "--",
        "Treat none": ":",
    }
    for ax, horizon in zip(axes, horizons):
        sub = curves.loc[curves["horizon_years"] == horizon]
        for method in ["Clinical Cox", "Model risk", "Clinical + model risk", "Treat all", "Treat none"]:
            method_df = sub.loc[sub["method"] == method].sort_values("threshold")
            ax.plot(
                method_df["threshold"],
                method_df["net_benefit"],
                label=method,
                color=colors[method],
                linestyle=linestyles[method],
                linewidth=2.0 if method == "Clinical + model risk" else 1.5,
            )
        prevalence = sub["prevalence"].iloc[0]
        n_eval = int(sub["n_evaluable"].max())
        ax.set_title(f"{horizon:g}-year OS decision curve\nn={n_eval}, event prevalence={prevalence:.3f}", fontsize=11, weight="bold")
        ax.set_xlabel("Threshold probability")
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Net benefit")
    axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Figure 8. Clinical decision-curve analysis using TCGA out-of-fold risk scores", fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(save_png, dpi=300, bbox_inches="tight")
    fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="evaluation/results/tcga_clinical_incremental_predictions.csv")
    parser.add_argument("--horizons", nargs="*", type=float, default=[3.0, 5.0])
    parser.add_argument("--threshold_min", type=float, default=0.05)
    parser.add_argument("--threshold_max", type=float, default=0.50)
    parser.add_argument("--threshold_step", type=float, default=0.01)
    args = parser.parse_args()

    input_path = PROJECT_ROOT / args.input
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    tables_dir = PROJECT_ROOT / "manuscript" / "tables"
    figures_dir = PROJECT_ROOT / "manuscript" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(input_path)
    thresholds = np.arange(args.threshold_min, args.threshold_max + args.threshold_step / 2, args.threshold_step)

    all_curves = []
    all_probs = []
    for horizon in args.horizons:
        horizon_df = _make_time_binary(base, horizon * 365.25)
        curves, probs = _decision_curves(horizon_df, thresholds, horizon)
        all_curves.append(curves)
        probs.insert(0, "horizon_years", horizon)
        all_probs.append(probs)

    curves_df = pd.concat(all_curves, ignore_index=True)
    probs_df = pd.concat(all_probs, ignore_index=True)
    selected, integrated = _summarize_curves(curves_df, selected_thresholds=[0.10, 0.20, 0.30])

    curves_df.to_csv(results_dir / "tcga_decision_curve.csv", index=False)
    probs_df.to_csv(results_dir / "tcga_decision_curve_probabilities.csv", index=False)
    selected.to_csv(results_dir / "tcga_decision_curve_selected_thresholds.csv", index=False)
    integrated.to_csv(results_dir / "tcga_decision_curve_integrated.csv", index=False)

    selected.to_csv(tables_dir / "table_decision_curve_selected_thresholds.csv", index=False)
    integrated.to_csv(tables_dir / "table_decision_curve_integrated.csv", index=False)
    (tables_dir / "table_decision_curve_selected_thresholds.tex").write_text(
        selected.to_latex(index=False, float_format="%.4g"),
        encoding="utf-8",
    )
    (tables_dir / "table_decision_curve_integrated.tex").write_text(
        integrated.to_latex(index=False, float_format="%.4g"),
        encoding="utf-8",
    )

    _plot(curves_df, figures_dir / "figure_8_decision_curve.png", figures_dir / "figure_8_decision_curve.pdf")

    print("Integrated net benefit:")
    print(integrated.to_string(index=False))
    print("\nSelected thresholds:")
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()

