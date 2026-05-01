"""Create manuscript-ready schematic and result figures.

Outputs:
    manuscript/figures/figure_1_method_framework.png
    manuscript/figures/figure_1_method_framework.pdf
    manuscript/figures/figure_4_cptac_external_validation.png
    manuscript/figures/figure_4_cptac_external_validation.pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "manuscript" / "figures"
TABLES_DIR = PROJECT_ROOT / "manuscript" / "tables"


COLORS = {
    "paper": "#F8F4EC",
    "ink": "#1F2A24",
    "muted": "#6B716A",
    "path": "#4F6F52",
    "rna": "#B26A2C",
    "prot": "#496A81",
    "clin": "#8A5A44",
    "prompt": "#C7A03B",
    "fusion": "#263D42",
    "head": "#7C3F35",
    "soft": "#E7DCC7",
}


def _box(ax, xy, width, height, text, facecolor, edgecolor="#1F2A24", fontsize=9, weight="normal"):
    rect = patches.FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.035",
        linewidth=1.2,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(rect)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=COLORS["ink"],
        weight=weight,
        linespacing=1.15,
    )
    return rect


def _arrow(ax, start, end, color="#1F2A24", lw=1.3, style="-|>"):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle=style, lw=lw, color=color, shrinkA=3, shrinkB=3),
    )


def make_figure_1() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 7.4), dpi=220)
    fig.patch.set_facecolor(COLORS["paper"])
    ax.set_facecolor(COLORS["paper"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.03,
        0.95,
        "MMRF-CRC: robust multimodal fusion under real missing modalities",
        fontsize=16,
        weight="bold",
        color=COLORS["ink"],
        ha="left",
    )
    ax.text(
        0.03,
        0.91,
        "TCGA training and internal CV; CPTAC external inference; SurGen retained as planned validation",
        fontsize=9.5,
        color=COLORS["muted"],
        ha="left",
    )

    _box(ax, (0.035, 0.72), 0.17, 0.12, "TCGA-COAD/READ\n5-fold training\nPath + RNA + clinical", "#DED3BB", fontsize=9)
    _box(ax, (0.035, 0.54), 0.17, 0.12, "CPTAC-COAD\nexternal inference\nPath/RNA/prot/clinical", "#DED3BB", fontsize=9)
    _box(ax, (0.035, 0.36), 0.17, 0.12, "SurGen\nplanned external cohort\nnot used in current results", "#EFE7D8", fontsize=8.5)

    modality_specs = [
        ("WSI patches\nUNI features", COLORS["path"], 0.27, 0.78, "Path encoder\nattention MIL"),
        ("RNA-seq\n2,000 MAD genes", COLORS["rna"], 0.27, 0.62, "RNA encoder\nMLP"),
        ("Proteomics\nCPTAC only", COLORS["prot"], 0.27, 0.46, "Protein encoder\nexploratory"),
        ("Clinical\nage/stage/sex", COLORS["clin"], 0.27, 0.30, "Clinical encoder\nMLP"),
    ]

    for label, color, x, y, encoder in modality_specs:
        _box(ax, (x, y), 0.14, 0.095, label, color, edgecolor=color, fontsize=8.5)
        _box(ax, (x + 0.18, y), 0.14, 0.095, encoder, "#F1E8D7", fontsize=8.3)
        _arrow(ax, (x + 0.14, y + 0.047), (x + 0.18, y + 0.047), color=color)

    _box(ax, (0.50, 0.60), 0.17, 0.13, "Missing-modality\nprompt generator\navailability-aware tokens", COLORS["prompt"], fontsize=9, weight="bold")
    _box(ax, (0.50, 0.40), 0.17, 0.13, "Real modality mask\nfull / no path / no RNA\nrandom 30/50/70%", "#E7DCC7", fontsize=8.7)
    _box(ax, (0.72, 0.50), 0.17, 0.16, "Cross-modal fusion\n4-head attention\nmodality + availability\nembeddings", "#BAC6B8", fontsize=9, weight="bold")

    for _, color, _, y, _ in modality_specs:
        _arrow(ax, (0.59, y + 0.047), (0.72, 0.56), color=color, lw=1.0)
    _arrow(ax, (0.67, 0.665), (0.72, 0.60), color=COLORS["prompt"], lw=1.5)
    _arrow(ax, (0.67, 0.465), (0.72, 0.535), color=COLORS["muted"], lw=1.3)

    _box(ax, (0.91, 0.66), 0.075, 0.095, "OS risk\nsurvival head", "#E8C9B5", fontsize=8)
    _box(ax, (0.91, 0.52), 0.075, 0.095, "KRAS\nBRAF\nNRAS", "#E8C9B5", fontsize=8)
    _box(ax, (0.91, 0.38), 0.075, 0.095, "Missing\nrobustness\nanalysis", "#E8C9B5", fontsize=8)
    _arrow(ax, (0.89, 0.58), (0.91, 0.705), color=COLORS["fusion"])
    _arrow(ax, (0.89, 0.58), (0.91, 0.565), color=COLORS["fusion"])
    _arrow(ax, (0.89, 0.58), (0.91, 0.425), color=COLORS["fusion"])

    ax.text(0.03, 0.15, "Primary endpoint: OS", fontsize=10.5, weight="bold", color=COLORS["ink"])
    ax.text(
        0.03,
        0.105,
        "Main evidence: TCGA five-fold CV, missing-modality degradation, cautious CPTAC external inference",
        fontsize=9,
        color=COLORS["muted"],
    )
    ax.text(
        0.03,
        0.065,
        "Interpretation guardrail: proteomics and SurGen are exploratory/planned in the current result set",
        fontsize=9,
        color=COLORS["muted"],
    )

    fig.tight_layout(pad=0.4)
    fig.savefig(FIGURES_DIR / "figure_1_method_framework.png", dpi=300, facecolor=fig.get_facecolor())
    fig.savefig(FIGURES_DIR / "figure_1_method_framework.pdf", facecolor=fig.get_facecolor())
    plt.close(fig)


def _parse_ci(ci: str) -> tuple[float, float]:
    low, high = str(ci).split("-")
    return float(low), float(high)


def make_figure_4() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cptac = pd.read_csv(TABLES_DIR / "table_cptac_external_validation_ci.csv")
    prot = pd.read_csv(TABLES_DIR / "table_cptac_proteomics_contribution.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    labels = cptac["scenario"].tolist()
    values = cptac["c_index"].astype(float).to_numpy()
    lows = []
    highs = []
    for ci in cptac["c_index_ci95"]:
        low, high = _parse_ci(ci)
        lows.append(low)
        highs.append(high)
    lows = np.asarray(lows)
    highs = np.asarray(highs)
    x = np.arange(len(labels))
    colors = ["#496A81", "#B26A2C", "#7D9270", "#8A5A44"]
    ax.bar(x, values, color=colors, alpha=0.88)
    ax.errorbar(x, values, yerr=[values - lows, highs - values], fmt="none", ecolor="#1F2A24", lw=1.2, capsize=4)
    ax.axhline(0.5, color="#666666", linestyle="--", lw=1.0)
    ax.set_ylabel("OS C-index")
    ax.set_ylim(0.15, 0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.2)
    ax.set_title("A. CPTAC external inference", loc="left", fontsize=12, weight="bold")
    for idx, row in cptac.iterrows():
        ax.text(
            idx,
            values[idx] + 0.035,
            f"n={int(row['n_samples'])}\nevents={int(row['n_events'])}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#333333",
        )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)

    ax = axes[1]
    prot_labels = ["OS C-index", "KRAS AUROC", "BRAF AUROC", "NRAS AUROC"]
    metric_order = ["c_index", "kras_auroc", "braf_auroc", "nras_auroc"]
    plot_df = prot.set_index("metric").loc[metric_order]
    deltas = plot_df["delta"].astype(float).to_numpy()
    y = np.arange(len(metric_order))
    delta_colors = ["#4F6F52" if delta >= 0 else "#9D4E3A" for delta in deltas]
    ax.barh(y, deltas, color=delta_colors, alpha=0.9)
    ax.axvline(0, color="#222222", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(prot_labels, fontsize=8.5)
    ax.set_xlabel("Delta after adding proteomics")
    ax.set_title("B. Exploratory proteomics contribution", loc="left", fontsize=12, weight="bold")
    ax.set_xlim(min(-0.20, float(np.nanmin(deltas)) - 0.04), max(0.08, float(np.nanmax(deltas)) + 0.04))
    for idx, delta in enumerate(deltas):
        ha = "left" if delta >= 0 else "right"
        offset = 0.006 if delta >= 0 else -0.006
        ax.text(delta + offset, idx, f"{delta:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.18)
    ax.text(
        0.0,
        -0.24,
        "Note: proteomics is zero-shot exploratory because TCGA training lacks proteomics.",
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
        ha="left",
    )

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIGURES_DIR / "figure_4_cptac_external_validation.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "figure_4_cptac_external_validation.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_figure_1()
    make_figure_4()
    print(f"Wrote figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()

