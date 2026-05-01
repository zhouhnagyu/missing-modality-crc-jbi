"""Create final supplementary figures for completed evidence packages."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "manuscript" / "tables"
FIGURES_DIR = PROJECT_ROOT / "manuscript" / "figures"


PALETTE = {
    "ink": "#1F2A24",
    "muted": "#6B716A",
    "full": "#4F6F52",
    "accent": "#B26A2C",
    "blue": "#496A81",
    "red": "#9D4E3A",
    "gold": "#C7A03B",
    "gray": "#B9B6AA",
}


def _save(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _parse_score(text: str) -> float:
    return float(str(text).split()[0])


def figure_13_ablation_and_training() -> None:
    ablation = pd.read_csv(TABLES_DIR / "table_tcga_ablation_full_5fold.csv")
    train = pd.read_csv(TABLES_DIR / "table_missing_training_protocol_robustness.csv")
    train = train.loc[train["scenario"].isin(["full", "no_path", "no_rna", "path_only", "random_70"])].copy()

    label_map = {
        "full_model": "Full model",
        "no_prompt": "No prompt",
        "zero_fill": "Zero-fill",
        "mean_fill": "Mean-fill",
        "masked_mean_fusion": "Mask-aware mean",
        "concat_fusion": "Concat fusion",
        "no_align_loss": "No alignment",
        "no_recon_loss": "No reconstruction",
        "random_mask_only": "Random mask only",
        "no_curriculum": "No curriculum",
    }
    ablation["label"] = ablation["variant"].map(label_map).fillna(ablation["variant"])
    ablation = ablation.sort_values("c_index_mean")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    colors = [PALETTE["full"] if v == "full_model" else PALETTE["blue"] for v in ablation["variant"]]
    y = np.arange(len(ablation))
    ax.barh(y, ablation["c_index_mean"], xerr=ablation["c_index_std"], color=colors, alpha=0.9, capsize=3)
    ax.axvline(0.5, color="#777777", linestyle="--", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(ablation["label"], fontsize=8.5)
    ax.set_xlabel("TCGA OS C-index, mean +/- SD")
    ax.set_title("A. Complete five-fold ablation", loc="left", fontsize=12, weight="bold")
    ax.set_xlim(0.55, 0.78)
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    pivot = train.pivot_table(index="scenario", columns="variant", values="c_index_mean")
    scenario_order = ["full", "no_path", "no_rna", "path_only", "random_70"]
    variant_order = ["full_no_mask", "random30", "random50", "curriculum_existing", "ctranspath_existing"]
    labels = {
        "full_no_mask": "No mask",
        "random30": "Random 30%",
        "random50": "Random 50%",
        "curriculum_existing": "Curriculum",
        "ctranspath_existing": "CTransPath",
    }
    colors = {
        "full_no_mask": PALETTE["gray"],
        "random30": PALETTE["gold"],
        "random50": PALETTE["accent"],
        "curriculum_existing": PALETTE["full"],
        "ctranspath_existing": PALETTE["blue"],
    }
    x = np.arange(len(scenario_order))
    width = 0.15
    for idx, variant in enumerate(variant_order):
        if variant not in pivot.columns:
            continue
        offsets = x + (idx - 2) * width
        values = pivot.reindex(scenario_order)[variant].to_numpy(dtype=float)
        ax.plot(offsets, values, marker="o", lw=1.8, label=labels[variant], color=colors[variant])
    ax.axhline(0.5, color="#777777", linestyle="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Full", "No path", "No RNA", "Path only", "Random 70%"], rotation=25, ha="right")
    ax.set_ylabel("TCGA OS C-index")
    ax.set_ylim(0.45, 0.78)
    ax.set_title("B. Training-time missingness protocols", loc="left", fontsize=12, weight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Final robustness evidence: ablation and training-time missingness", fontsize=14, weight="bold", y=1.02)
    _save(fig, "figure_13_ablation_and_training_protocols")


def figure_14_cptac_endpoint_and_foundation() -> None:
    endpoint = pd.read_csv(TABLES_DIR / "table_cptac_endpoint_expansion_highlights.csv")
    foundation = pd.read_csv(TABLES_DIR / "table_path_foundation_feature_comparison.csv")

    endpoint = endpoint.loc[
        endpoint["endpoint"].isin(["tumor_present_event", "new_tumor_event_binary", "disease_activity_event"])
        & endpoint["scenario"].eq("path_prot_clin")
        & endpoint["score"].eq("risk_score")
    ].copy()
    endpoint["auroc"] = endpoint["auroc_fmt"].map(_parse_score)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    pivot = endpoint.pivot_table(index="endpoint", columns="feature_source", values="auroc")
    order = ["new_tumor_event_binary", "tumor_present_event", "disease_activity_event"]
    names = ["New tumor event", "Tumor present", "Disease activity"]
    x = np.arange(len(order))
    width = 0.34
    original = pivot.reindex(order).get("Original WSI features")
    ctrans = pivot.reindex(order).get("CTransPath WSI features")
    if original is not None:
        ax.bar(x - width / 2, original, width=width, label="Original WSI", color=PALETTE["gray"])
    if ctrans is not None:
        ax.bar(x + width / 2, ctrans, width=width, label="CTransPath WSI", color=PALETTE["blue"])
    ax.axhline(0.5, color="#777777", linestyle="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Exploratory CPTAC AUROC")
    ax.set_ylim(0.45, 0.88)
    ax.set_title("A. CPTAC disease-activity endpoint transfer", loc="left", fontsize=12, weight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    cptac = foundation.loc[foundation["cohort"].eq("CPTAC-COAD")].copy()
    cptac = cptac.loc[cptac["setting"].isin(["path_only", "path_rna_clin", "path_prot_clin", "path_rna_prot_clin"])]
    cptac["setting_label"] = cptac["setting"].map(
        {
            "path_only": "Path only",
            "path_rna_clin": "Path+RNA+Clin",
            "path_prot_clin": "Path+Prot+Clin",
            "path_rna_prot_clin": "Path+RNA+Prot+Clin",
        }
    )
    pivot = cptac.pivot_table(index="setting_label", columns="feature_source", values="c_index_mean")
    order = ["Path only", "Path+RNA+Clin", "Path+Prot+Clin", "Path+RNA+Prot+Clin"]
    x = np.arange(len(order))
    width = 0.34
    ax.bar(x - width / 2, pivot.reindex(order)["Original WSI features"], width=width, color=PALETTE["gray"], label="Original WSI")
    ax.bar(x + width / 2, pivot.reindex(order)["CTransPath WSI features"], width=width, color=PALETTE["blue"], label="CTransPath WSI")
    ax.axhline(0.5, color="#777777", linestyle="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=25, ha="right", fontsize=8.2)
    ax.set_ylabel("CPTAC OS C-index")
    ax.set_ylim(0.25, 0.78)
    ax.set_title("B. CPTAC pathology feature transfer", loc="left", fontsize=12, weight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("CPTAC external evidence after endpoint and foundation-feature expansion", fontsize=14, weight="bold", y=1.02)
    _save(fig, "figure_14_cptac_endpoint_and_foundation_transfer")


def figure_15_statistical_reporting_map() -> None:
    checklist = pd.read_csv(TABLES_DIR / "table_statistical_reporting_checklist.csv")
    tests = pd.read_csv(TABLES_DIR / "table_statistical_hypothesis_tests.csv")
    counts = tests.groupby("family").size().sort_values(ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    y = np.arange(len(counts))
    ax.barh(y, counts.values, color=PALETTE["full"], alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(counts.index, fontsize=8)
    ax.set_xlabel("Number of comparison rows")
    ax.set_title("A. Hypothesis-test coverage by family", loc="left", fontsize=12, weight="bold")
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    status = checklist["status"].str.lower().eq("complete").astype(int)
    y = np.arange(len(checklist))
    ax.barh(y, status, color=PALETTE["blue"], alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(checklist["item"], fontsize=7.5)
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Missing", "Complete"])
    ax.set_title("B. Statistical reporting checklist", loc="left", fontsize=12, weight="bold")
    ax.grid(axis="x", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Unified statistical reporting package", fontsize=14, weight="bold", y=1.02)
    _save(fig, "figure_15_statistical_reporting_map")


def main() -> None:
    figure_13_ablation_and_training()
    figure_14_cptac_endpoint_and_foundation()
    figure_15_statistical_reporting_map()
    print(f"Wrote final supplementary figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

