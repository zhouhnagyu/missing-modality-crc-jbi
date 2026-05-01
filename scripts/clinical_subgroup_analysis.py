"""Clinical subgroup analysis for TCGA out-of-fold risk scores.

This script joins out-of-fold TCGA predictions with raw clinical metadata and
reports subgroup-specific discrimination and risk association. It is designed
to answer reviewer-facing questions such as whether performance is confined to
only one clinical stratum.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.base_dataset import MultimodalCRCDataset
from utils.clinical_utils import standardize_clinical


def _normalize(sample_id: str) -> str:
    return MultimodalCRCDataset._normalize_sample_id(sample_id)


def _c_index(times: np.ndarray, events: np.ndarray, risks: np.ndarray) -> float:
    from lifelines.utils import concordance_index

    return float(concordance_index(times, -risks, events))


def _cox_hr_per_sd(df: pd.DataFrame) -> dict[str, float]:
    from lifelines import CoxPHFitter

    work = df[["os_time", "os_event", "risk"]].dropna().copy()
    if work["os_event"].sum() < 5 or len(work) < 20:
        return {
            "hazard_ratio_per_sd": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "wald_p": float("nan"),
        }

    risk_std = float(work["risk"].std(ddof=0))
    if not np.isfinite(risk_std) or risk_std < 1e-8:
        return {
            "hazard_ratio_per_sd": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "wald_p": float("nan"),
        }
    work["risk_z"] = (work["risk"] - work["risk"].mean()) / risk_std
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(work[["os_time", "os_event", "risk_z"]], duration_col="os_time", event_col="os_event")
    summary = cph.summary.loc["risk_z"]
    hr = float(math.exp(summary["coef"]))
    low = float(math.exp(summary["coef lower 95%"]))
    high = float(math.exp(summary["coef upper 95%"]))
    p = float(summary["p"])
    return {
        "hazard_ratio_per_sd": hr,
        "ci95_low": low,
        "ci95_high": high,
        "wald_p": p,
    }


def _high_low_km(df: pd.DataFrame) -> dict[str, float]:
    from lifelines import CoxPHFitter
    from lifelines.statistics import logrank_test

    work = df[["os_time", "os_event", "risk"]].dropna().copy()
    if work["os_event"].sum() < 5 or len(work) < 20:
        return {"logrank_p": float("nan"), "high_vs_low_hr": float("nan")}
    cutoff = float(work["risk"].median())
    work["high_risk"] = (work["risk"] >= cutoff).astype(int)
    high = work["high_risk"] == 1
    low = ~high
    if high.sum() < 5 or low.sum() < 5:
        return {"logrank_p": float("nan"), "high_vs_low_hr": float("nan")}
    logrank = logrank_test(
        work.loc[high, "os_time"],
        work.loc[low, "os_time"],
        event_observed_A=work.loc[high, "os_event"],
        event_observed_B=work.loc[low, "os_event"],
    )
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(work[["os_time", "os_event", "high_risk"]], duration_col="os_time", event_col="os_event")
    coef = float(cph.summary.loc["high_risk", "coef"])
    return {"logrank_p": float(logrank.p_value), "high_vs_low_hr": float(math.exp(coef))}


def _interaction_p(df: pd.DataFrame, group_col: str) -> float:
    from lifelines import CoxPHFitter

    work = df[["os_time", "os_event", "risk", group_col]].dropna().copy()
    if work[group_col].nunique(dropna=True) != 2 or work["os_event"].sum() < 10:
        return float("nan")
    risk_std = float(work["risk"].std(ddof=0))
    if not np.isfinite(risk_std) or risk_std < 1e-8:
        return float("nan")
    work["risk_z"] = (work["risk"] - work["risk"].mean()) / risk_std
    # map to 0/1 deterministically
    levels = sorted(work[group_col].astype(str).unique().tolist())
    mapping = {levels[0]: 0.0, levels[1]: 1.0}
    work["group_bin"] = work[group_col].astype(str).map(mapping).astype(float)
    work["interaction"] = work["risk_z"] * work["group_bin"]
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(work[["os_time", "os_event", "risk_z", "group_bin", "interaction"]], duration_col="os_time", event_col="os_event")
    return float(cph.summary.loc["interaction", "p"])


def _load_raw_clinical() -> pd.DataFrame:
    clinical_path = Path(r"/path/to/public_crc_datasets\tcga\metadata\clinical_cases.csv")
    clinical = pd.read_csv(clinical_path)
    clinical = standardize_clinical(clinical, cohort="tcga").copy()
    clinical["sample_id_norm"] = clinical["sample_id"].map(_normalize)
    clinical["age_years"] = pd.to_numeric(clinical["age"], errors="coerce") / 365.25
    clinical["sex_group"] = clinical["sex"].astype(str).str.lower().replace({"nan": "unknown"})
    clinical["stage_group"] = clinical["stage"].map(
        lambda v: "Stage I-II"
        if pd.notna(v) and float(v) <= 2.0
        else ("Stage III-IV" if pd.notna(v) and float(v) >= 3.0 else np.nan)
    )
    clinical["age_group"] = clinical["age_years"].map(
        lambda v: "<65" if pd.notna(v) and float(v) < 65.0 else (">=65" if pd.notna(v) else np.nan)
    )
    clinical["site_group"] = clinical["project_id"].astype(str).map(
        lambda v: "Colon (COAD)" if "COAD" in v else ("Rectum (READ)" if "READ" in v else np.nan)
    )
    return clinical


def _analyze_group(df: pd.DataFrame, variable: str) -> tuple[pd.DataFrame, float]:
    rows: list[dict[str, float | int | str]] = []
    valid = df.dropna(subset=[variable]).copy()
    interaction_p = _interaction_p(valid, variable)
    for level, sub in valid.groupby(variable):
        if not isinstance(level, str):
            level = str(level)
        n = int(len(sub))
        events = int(sub["os_event"].sum())
        cindex = _c_index(sub["os_time"].to_numpy(dtype=float), sub["os_event"].to_numpy(dtype=float), sub["risk"].to_numpy(dtype=float))
        hr_info = _cox_hr_per_sd(sub)
        km_info = _high_low_km(sub)
        rows.append(
            {
                "subgroup_variable": variable,
                "subgroup_level": level,
                "n_samples": n,
                "n_events": events,
                "os_c_index": cindex,
                "hazard_ratio_per_sd": hr_info["hazard_ratio_per_sd"],
                "ci95_low": hr_info["ci95_low"],
                "ci95_high": hr_info["ci95_high"],
                "wald_p": hr_info["wald_p"],
                "logrank_p_high_low": km_info["logrank_p"],
                "high_vs_low_hr": km_info["high_vs_low_hr"],
                "interaction_p": interaction_p,
            }
        )
    return pd.DataFrame(rows), interaction_p


def _plot_forest(df: pd.DataFrame, save_png: Path, save_pdf: Path) -> None:
    plot_df = df.dropna(subset=["hazard_ratio_per_sd", "ci95_low", "ci95_high"]).copy()
    plot_df["label"] = plot_df.apply(
        lambda row: f"{row['subgroup_variable']}: {row['subgroup_level']} (n={int(row['n_samples'])}, e={int(row['n_events'])})",
        axis=1,
    )
    plot_df = plot_df.sort_values(["subgroup_variable", "subgroup_level"], ascending=[True, True]).reset_index(drop=True)
    y = np.arange(len(plot_df))[::-1]

    fig_h = max(4.8, 0.55 * len(plot_df) + 1.5)
    fig, ax = plt.subplots(figsize=(8.2, fig_h), dpi=220)
    ax.errorbar(
        plot_df["hazard_ratio_per_sd"],
        y,
        xerr=[
            plot_df["hazard_ratio_per_sd"] - plot_df["ci95_low"],
            plot_df["ci95_high"] - plot_df["hazard_ratio_per_sd"],
        ],
        fmt="o",
        color="#496A81",
        ecolor="#8FB5C7",
        elinewidth=2,
        capsize=3,
        markersize=5,
    )
    ax.axvline(1.0, color="#444444", linestyle="--", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"], fontsize=9)
    ax.set_xlabel("Hazard ratio per 1-SD increase in model risk")
    ax.set_title("TCGA clinical subgroup analysis", fontsize=13, weight="bold")
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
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

    predictions = pd.read_csv(results_dir / "tcga_cv_predictions.csv")
    predictions["sample_id_norm"] = predictions["sample_id"].map(_normalize)
    clinical = _load_raw_clinical()

    frame = predictions.merge(clinical, on="sample_id_norm", how="left", suffixes=("", "_clin"))
    frame["sex_group"] = frame["sex_group"].replace({"not reported": np.nan, "unknown": np.nan})
    frame["site_group"] = frame["site_group"].replace({"nan": np.nan})

    subgroup_frames = []
    interactions = []
    for variable in ["stage_group", "age_group", "sex_group", "site_group"]:
        sub_df, interaction_p = _analyze_group(frame, variable)
        subgroup_frames.append(sub_df)
        interactions.append({"subgroup_variable": variable, "interaction_p": interaction_p})

    subgroup_df = pd.concat(subgroup_frames, ignore_index=True)
    interaction_df = pd.DataFrame(interactions)

    subgroup_df.to_csv(results_dir / "tcga_clinical_subgroups.csv", index=False)
    interaction_df.to_csv(results_dir / "tcga_clinical_subgroup_interactions.csv", index=False)

    table = subgroup_df.copy()
    table["os_c_index"] = table["os_c_index"].map(lambda v: f"{v:.3f}" if np.isfinite(v) else "NA")
    table["risk_hr_per_sd"] = table.apply(
        lambda row: (
            f"{row['hazard_ratio_per_sd']:.2f} ({row['ci95_low']:.2f}-{row['ci95_high']:.2f})"
            if np.isfinite(row["hazard_ratio_per_sd"])
            else "NA"
        ),
        axis=1,
    )
    table["wald_p"] = table["wald_p"].map(lambda v: f"{v:.3g}" if np.isfinite(v) else "NA")
    table["interaction_p"] = table["interaction_p"].map(lambda v: f"{v:.3g}" if np.isfinite(v) else "NA")
    table = table[
        [
            "subgroup_variable",
            "subgroup_level",
            "n_samples",
            "n_events",
            "os_c_index",
            "risk_hr_per_sd",
            "wald_p",
            "interaction_p",
        ]
    ]
    table.to_csv(tables_dir / "table_clinical_subgroups.csv", index=False)
    (tables_dir / "table_clinical_subgroups.tex").write_text(table.to_latex(index=False), encoding="utf-8")

    interaction_df.to_csv(tables_dir / "table_clinical_subgroup_interactions.csv", index=False)
    (tables_dir / "table_clinical_subgroup_interactions.tex").write_text(
        interaction_df.to_latex(index=False, float_format="%.4g"),
        encoding="utf-8",
    )

    _plot_forest(
        subgroup_df,
        figures_dir / "figure_11_clinical_subgroups.png",
        figures_dir / "figure_11_clinical_subgroups.pdf",
    )

    print(table.to_string(index=False))
    print()
    print(interaction_df.to_string(index=False))


if __name__ == "__main__":
    main()

