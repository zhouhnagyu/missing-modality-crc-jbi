"""Create the JBI-ready Figure 1 architecture/study-design schematic."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


FIG_DIR = Path("manuscript/figures")


COLORS = {
    "bg": "#F7F2E8",
    "ink": "#1C2A24",
    "muted": "#5F6860",
    "panel": "#FFF9EC",
    "tcga": "#DCCFAF",
    "cptac": "#D8E1D6",
    "surgen": "#EADDD2",
    "path": "#4E7454",
    "rna": "#B86B28",
    "prot": "#4E7288",
    "clin": "#9A6149",
    "mask": "#D3AA35",
    "fusion": "#B7C4B6",
    "loss": "#EBC9B5",
    "compare": "#CAD7EA",
    "line": "#24352E",
}


def rounded_box(
    ax,
    xy: tuple[float, float],
    wh: tuple[float, float],
    text: str,
    fc: str,
    ec: str | None = None,
    fontsize: int = 11,
    weight: str = "normal",
    color: str | None = None,
    radius: float = 0.035,
    lw: float = 1.8,
    ha: str = "center",
) -> FancyBboxPatch:
    ec = ec or COLORS["line"]
    color = color or COLORS["ink"]
    box = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + wh[0] / 2,
        xy[1] + wh[1] / 2,
        text,
        ha=ha,
        va="center",
        fontsize=fontsize,
        color=color,
        weight=weight,
        linespacing=1.18,
    )
    return box


def label(ax, x: float, y: float, text: str, size: int = 11, weight: str = "normal", color: str | None = None) -> None:
    ax.text(x, y, text, ha="left", va="center", fontsize=size, weight=weight, color=color or COLORS["ink"])


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str | None = None,
    lw: float = 2.0,
    rad: float = 0.0,
    style: str = "-|>",
) -> None:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=14,
        linewidth=lw,
        color=color or COLORS["line"],
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=4,
        shrinkB=4,
    )
    ax.add_patch(patch)


def draw_panel_header(ax, x: float, y: float, letter: str, title: str) -> None:
    ax.add_patch(Rectangle((x, y - 0.026), 0.032, 0.052, facecolor=COLORS["ink"], edgecolor="none"))
    ax.text(x + 0.016, y, letter, color="white", weight="bold", fontsize=13, ha="center", va="center")
    ax.text(x + 0.043, y, title, color=COLORS["ink"], weight="bold", fontsize=13, ha="left", va="center")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=220)
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.035,
        0.955,
        "MMRF-CRC: missing-modality-aware multimodal fusion for colorectal cancer",
        fontsize=20,
        weight="bold",
        color=COLORS["ink"],
        ha="left",
        va="center",
    )
    ax.text(
        0.035,
        0.915,
        "TCGA training and five-fold validation; CPTAC and SurGen retained for zero-shot/supplementary external evidence",
        fontsize=11.5,
        color=COLORS["muted"],
        ha="left",
        va="center",
    )

    draw_panel_header(ax, 0.035, 0.855, "A", "Cohorts")
    rounded_box(
        ax,
        (0.04, 0.715),
        (0.19, 0.105),
        "TCGA-COAD/READ\ntraining + 5-fold CV\npath + RNA + clinical\nn=625, OS events=130",
        COLORS["tcga"],
        fontsize=10.5,
        weight="bold",
    )
    rounded_box(
        ax,
        (0.04, 0.585),
        (0.19, 0.095),
        "CPTAC-COAD\nexternal inference\npath/RNA/proteomics/clinical\nsparse OS events",
        COLORS["cptac"],
        fontsize=10.2,
    )
    rounded_box(
        ax,
        (0.04, 0.47),
        (0.19, 0.08),
        "SurGen\nsupplementary WSI-only\nexternal CRC evidence",
        COLORS["surgen"],
        fontsize=10.2,
    )

    draw_panel_header(ax, 0.285, 0.855, "B", "Modality encoders")
    modalities = [
        ("WSI patches\nUNI/CTransPath features", "Path encoder\ngated-attention MIL", COLORS["path"], 0.765),
        ("RNA-seq\n500/1000/2000 selected genes", "RNA encoder\nSNN", COLORS["rna"], 0.66),
        ("Proteomics\nCPTAC only", "Protein encoder\nSNN exploratory", COLORS["prot"], 0.555),
        ("Clinical\nage / stage / sex / site", "Clinical encoder\nMLP", COLORS["clin"], 0.45),
    ]
    for left_text, enc_text, color, y in modalities:
        rounded_box(ax, (0.285, y), (0.17, 0.068), left_text, color, ec=color, fontsize=9.6, color="white" if color in {COLORS["path"], COLORS["prot"], COLORS["clin"]} else COLORS["ink"], radius=0.025)
        rounded_box(ax, (0.49, y), (0.145, 0.068), enc_text, COLORS["panel"], fontsize=9.5, radius=0.022)
        arrow(ax, (0.455, y + 0.034), (0.49, y + 0.034), color=color, lw=2.2)

    draw_panel_header(ax, 0.285, 0.365, "C", "Completion and fusion")
    rounded_box(
        ax,
        (0.285, 0.18),
        (0.15, 0.08),
        "Observed modality mask\nfull / no path / no RNA\nrandom 10%-90%",
        "#EFE4C8",
        fontsize=8.8,
    )
    rounded_box(
        ax,
        (0.46, 0.18),
        (0.16, 0.08),
        "Prompt completion\nfor absent slots\nz_m = a_m e_m +\n(1-a_m) p_m",
        COLORS["mask"],
        fontsize=8.5,
        weight="bold",
    )
    rounded_box(
        ax,
        (0.64, 0.18),
        (0.18, 0.08),
        "Modality-aware\ncross-attention fusion\nqueries + type/availability",
        COLORS["fusion"],
        fontsize=8.6,
        weight="bold",
    )
    rounded_box(
        ax,
        (0.46, 0.285),
        (0.16, 0.052),
        "Encoded embeddings e_m\nshared 256-dimensional space",
        "#F3E9D3",
        fontsize=8.4,
    )
    arrow(ax, (0.435, 0.22), (0.46, 0.22), color=COLORS["mask"], lw=2.0)
    arrow(ax, (0.54, 0.285), (0.54, 0.26), color=COLORS["mask"], lw=1.8)
    arrow(ax, (0.62, 0.22), (0.64, 0.22), color=COLORS["mask"], lw=2.2)
    arrow(ax, (0.565, 0.44), (0.54, 0.337), color=COLORS["line"], lw=1.8, rad=0.05)

    draw_panel_header(ax, 0.69, 0.855, "D", "Training objectives and evidence")
    rounded_box(ax, (0.70, 0.725), (0.13, 0.075), "OS survival head\ndiscrete-time hazards", COLORS["loss"], fontsize=9.5)
    rounded_box(ax, (0.84, 0.725), (0.12, 0.075), "Molecular heads\nKRAS / BRAF / NRAS", COLORS["loss"], fontsize=9.5)
    rounded_box(ax, (0.70, 0.615), (0.13, 0.075), "Auxiliary losses\nalignment + reconstruction", COLORS["loss"], fontsize=9.2)
    rounded_box(ax, (0.84, 0.615), (0.12, 0.075), "Curriculum masking\nwarm-up to 70%", COLORS["loss"], fontsize=9.2)
    arrow(ax, (0.82, 0.225), (0.76, 0.725), color=COLORS["line"], lw=2.2, rad=0.10)
    arrow(ax, (0.82, 0.225), (0.90, 0.725), color=COLORS["line"], lw=2.2, rad=-0.08)

    rounded_box(
        ax,
        (0.70, 0.455),
        (0.26, 0.105),
        "Reviewer-facing robustness evidence\ncontinuous degradation curve + paired tests\nMCAT-like and complete-case proxies",
        COLORS["compare"],
        fontsize=9.6,
        weight="bold",
    )
    rounded_box(
        ax,
        (0.70, 0.345),
        (0.26, 0.075),
        "External and explanatory analyses\nCPTAC endpoint audit, SurGen WSI-only,\nRNA/pathology/proteomics interpretability",
        "#E6DED0",
        fontsize=9.2,
    )
    arrow(ax, (0.73, 0.26), (0.79, 0.455), color=COLORS["line"], lw=2.0, rad=0.05)

    ax.text(
        0.035,
        0.07,
        "Primary endpoint: overall survival (OS).  Main claim: robust inference under realistic modality absence, not universal superiority of every component.",
        fontsize=12,
        weight="bold",
        color=COLORS["ink"],
        ha="left",
    )
    ax.text(
        0.035,
        0.035,
        "All external analyses are inference-only; CPTAC OS is sparse-event and SurGen is reported as supplementary WSI-only evidence.",
        fontsize=10.5,
        color=COLORS["muted"],
        ha="left",
    )

    out_png = FIG_DIR / "figure_1_method_framework.png"
    out_pdf = FIG_DIR / "figure_1_method_framework.pdf"
    fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(out_pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(out_png)
    print(out_pdf)


if __name__ == "__main__":
    main()

