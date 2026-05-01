from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FIGSIZE_SINGLE = (4, 3.5)
FIGSIZE_WIDE = (8, 3.5)
DPI = 300
FONT_SIZE = 8

plt.rcParams.update({
    "font.size": FONT_SIZE,
    "font.family": "Arial",
    "axes.titlesize": FONT_SIZE + 1,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE - 1,
    "ytick.labelsize": FONT_SIZE - 1,
    "legend.fontsize": FONT_SIZE - 1,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
})


def _prepare_save_path(save_path: Path | None, default_name: str) -> Path:
    path = save_path or Path("interpretability/figures") / default_name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_wsi_attention(slide_path: Path, coords: np.ndarray,
                       weights: np.ndarray, save_path: Path) -> None:
    """Overlay attention heatmap on WSI thumbnail."""
    save_path = _prepare_save_path(save_path, f"{slide_path.stem}_attention.pdf")
    plt.figure(figsize=(5, 5))
    coords = np.asarray(coords)
    weights = np.asarray(weights)
    if coords.size:
        plt.scatter(coords[:, 0], coords[:, 1], c=weights[: len(coords)], cmap="magma", s=16)
        plt.colorbar(label="Attention")
    plt.title(slide_path.stem)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_gene_importance(ranking_df: pd.DataFrame, top_n: int = 30,
                         save_path: Path | None = None) -> None:
    """Horizontal bar plot of top important genes, colored by pathway."""
    save_path = _prepare_save_path(save_path, "gene_importance.pdf")
    subset = ranking_df.head(top_n).iloc[::-1]
    plt.figure(figsize=FIGSIZE_WIDE)
    sns.barplot(data=subset, x="importance_score", y="gene_name", palette="viridis")
    plt.xlabel("Importance score")
    plt.ylabel("Gene")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_gsea_results(gsea_df: pd.DataFrame, top_n: int = 10,
                      save_path: Path | None = None) -> None:
    """GSEA enrichment dot plot: NES vs pathway, dot size = -log10(FDR)."""
    save_path = _prepare_save_path(save_path, "gsea_results.pdf")
    subset = gsea_df.nsmallest(top_n, "fdr").copy()
    subset["neg_log_fdr"] = -np.log10(subset["fdr"].clip(lower=1.0e-12))
    plt.figure(figsize=FIGSIZE_WIDE)
    sns.scatterplot(
        data=subset,
        x="NES",
        y="pathway",
        size="neg_log_fdr",
        hue="NES",
        palette="coolwarm",
        sizes=(30, 160),
    )
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_cms_pathway_heatmap(cms_gsea_dict: dict[str, pd.DataFrame],
                             save_path: Path | None = None) -> None:
    """Heatmap: CMS subtypes x top pathways, color = NES."""
    save_path = _prepare_save_path(save_path, "cms_pathway_heatmap.pdf")
    rows = []
    for cms_name, gsea_df in cms_gsea_dict.items():
        top_df = gsea_df.nsmallest(5, "fdr")
        for _, row in top_df.iterrows():
            rows.append({"cms": cms_name, "pathway": row["pathway"], "NES": row["NES"]})
    pivot = pd.DataFrame(rows).pivot_table(index="cms", columns="pathway", values="NES", fill_value=0.0)
    plt.figure(figsize=FIGSIZE_WIDE)
    sns.heatmap(pivot, cmap="coolwarm", center=0.0)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_modality_attention_matrix(attn_matrix: np.ndarray,
                                   save_path: Path | None = None) -> None:
    """4x4 cross-modal attention heatmap."""
    save_path = _prepare_save_path(save_path, "modality_attention_matrix.pdf")
    labels = ["path", "rna", "prot", "clin"]
    plt.figure(figsize=FIGSIZE_SINGLE)
    sns.heatmap(attn_matrix, annot=True, fmt=".2f", cmap="rocket_r", xticklabels=labels, yticklabels=labels)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_modality_contribution(contribution_df: pd.DataFrame,
                                save_path: Path | None = None) -> None:
    """Grouped bar chart: info gain + unique info per modality."""
    save_path = _prepare_save_path(save_path, "modality_contribution.pdf")
    melted = contribution_df.melt(id_vars="modality", value_vars=["info_gain", "unique_info"])
    plt.figure(figsize=FIGSIZE_WIDE)
    sns.barplot(data=melted, x="modality", y="value", hue="variable", palette="Set2")
    plt.ylabel("Contribution")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_prompt_quality_tsne(real_embeds: dict, prompt_embeds: dict,
                              labels: np.ndarray,
                              save_path: Path | None = None) -> None:
    """t-SNE scatter: real vs prompted embeddings, colored by modality."""
    del labels
    save_path = _prepare_save_path(save_path, "prompt_quality_tsne.pdf")
    plt.figure(figsize=FIGSIZE_WIDE)
    palette = sns.color_palette("tab10", n_colors=max(len(real_embeds), 1))
    for idx, modality in enumerate(real_embeds):
        real = np.asarray(real_embeds[modality])
        prompt = np.asarray(prompt_embeds.get(modality, np.empty((0, 2))))
        if real.size:
            plt.scatter(real[:, 0], real[:, 1], s=10, alpha=0.6, color=palette[idx], label=f"{modality} real")
        if prompt.size:
            plt.scatter(prompt[:, 0], prompt[:, 1], s=10, alpha=0.6, marker="x", color=palette[idx], label=f"{modality} prompt")
    plt.legend(ncol=2, frameon=False)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_km_curves(risk_scores: np.ndarray, times: np.ndarray,
                   events: np.ndarray, n_groups: int = 2,
                   title: str = "", save_path: Path | None = None) -> None:
    """Kaplan-Meier survival curves stratified by predicted risk."""
    save_path = _prepare_save_path(save_path, "km_curves.pdf")
    plt.figure(figsize=FIGSIZE_WIDE)
    try:
        from lifelines import KaplanMeierFitter

        thresholds = np.quantile(risk_scores, np.linspace(0.0, 1.0, n_groups + 1)[1:-1]) if n_groups > 1 else np.array([])
        groups = np.digitize(risk_scores, thresholds, right=True)
        kmf = KaplanMeierFitter()
        for group in np.unique(groups):
            mask = groups == group
            kmf.fit(times[mask], events[mask], label=f"Group {group + 1}")
            kmf.plot(ci_show=False)
    except Exception:
        plt.plot(np.sort(times), np.linspace(1.0, 0.0, len(times)))
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Survival probability")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_degradation_curve(results: dict[str, pd.DataFrame],
                           save_path: Path | None = None) -> None:
    """C-index vs fraction of modalities available, one line per method."""
    save_path = _prepare_save_path(save_path, "degradation_curve.pdf")
    plt.figure(figsize=FIGSIZE_WIDE)
    for method, df in results.items():
        plot_df = df.copy()
        if "available_fraction" not in plot_df.columns:
            plot_df["available_fraction"] = plot_df.get("available_modalities", 1) / 4.0
        plt.plot(plot_df["available_fraction"], plot_df["c_index"], marker="o", label=method)
    plt.xlabel("Fraction of modalities available")
    plt.ylabel("C-index")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_pathway_stability(full_nes: pd.Series, partial_nes: pd.Series,
                            save_path: Path | None = None) -> None:
    """Scatter plot: NES(full) vs NES(partial) with identity line."""
    save_path = _prepare_save_path(save_path, "pathway_stability.pdf")
    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.scatter(full_nes, partial_nes, alpha=0.7)
    min_val = float(min(full_nes.min(), partial_nes.min()))
    max_val = float(max(full_nes.max(), partial_nes.max()))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="black")
    plt.xlabel("NES (full)")
    plt.ylabel("NES (partial)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

