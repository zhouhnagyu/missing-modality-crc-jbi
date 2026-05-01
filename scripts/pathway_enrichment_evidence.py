"""Pathway-level evidence from out-of-fold RNA interpretability.

This script performs two complementary analyses:

1. Rank-based pathway enrichment using signed gradient*input scores.
2. ORA using the top absolute-attribution genes.

No synthetic fallback pathway results are generated. If a gene-set library fails,
the failure is recorded in pathway_enrichment_status.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.stats import hypergeom, mannwhitneyu
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_LIBRARIES = [
    "MSigDB_Hallmark_2020",
    "KEGG_2021_Human",
    "Reactome_2022",
    "GO_Biological_Process_2023",
]


def _clean_term(term: str) -> str:
    term = re.sub(r"\s*\(GO:\d+\)", "", str(term))
    term = term.replace("HALLMARK_", "")
    term = term.replace("_", " ")
    return term.title()


def _download_library(library: str) -> dict[str, set[str]]:
    url = "https://maayanlab.cloud/Enrichr/geneSetLibrary"
    response = requests.get(
        url,
        params={"mode": "text", "libraryName": library},
        timeout=60,
    )
    response.raise_for_status()
    gene_sets: dict[str, set[str]] = {}
    for line in response.text.splitlines():
        parts = [part.strip() for part in line.split("\t")]
        if len(parts) < 3:
            continue
        term = parts[0]
        genes = {gene.upper() for gene in parts[1:] if gene.strip()}
        if genes:
            gene_sets[term] = genes
    if not gene_sets:
        raise ValueError(f"No gene sets parsed for {library}")
    return gene_sets


def _filter_gene_sets(
    gene_sets: dict[str, set[str]],
    universe: set[str],
    min_size: int = 5,
    max_size: int = 500,
) -> dict[str, set[str]]:
    filtered = {}
    for term, genes in gene_sets.items():
        overlap = genes & universe
        if min_size <= len(overlap) <= max_size:
            filtered[term] = overlap
    return filtered


def _run_rank_enrichment(ranking: pd.DataFrame, gene_sets: dict[str, set[str]], library: str) -> pd.DataFrame:
    scores = ranking.set_index("gene")["score"].astype(float)
    universe = set(scores.index)
    records = []
    for term, genes in _filter_gene_sets(gene_sets, universe).items():
        genes_in = sorted(genes & universe)
        genes_out = sorted(universe - set(genes_in))
        if len(genes_in) < 5 or len(genes_out) < 5:
            continue
        in_scores = scores.loc[genes_in].to_numpy(dtype=float)
        out_scores = scores.loc[genes_out].to_numpy(dtype=float)
        try:
            stat, pval = mannwhitneyu(in_scores, out_scores, alternative="two-sided")
        except ValueError:
            continue
        mean_in = float(np.mean(in_scores))
        mean_out = float(np.mean(out_scores))
        records.append(
            {
                "library": library,
                "pathway": term,
                "pathway_clean": _clean_term(term),
                "n_genes": len(genes_in),
                "mean_score_in": mean_in,
                "mean_score_out": mean_out,
                "mean_score_delta": mean_in - mean_out,
                "direction": "higher_risk" if mean_in > mean_out else "lower_risk",
                "u_statistic": float(stat),
                "pval": float(pval),
                "leading_genes": ";".join(
                    scores.loc[genes_in].abs().sort_values(ascending=False).head(20).index.tolist()
                ),
            }
        )
    out = pd.DataFrame(records)
    if out.empty:
        return out
    out["fdr"] = multipletests(out["pval"].to_numpy(dtype=float), method="fdr_bh")[1]
    return out.sort_values(["fdr", "pval"], ascending=True, ignore_index=True)


def _run_ora(top_genes: list[str], background_genes: list[str], gene_sets: dict[str, set[str]], library: str) -> pd.DataFrame:
    universe = set(background_genes)
    top = set(top_genes) & universe
    n_universe = len(universe)
    n_top = len(top)
    records = []
    for term, genes in _filter_gene_sets(gene_sets, universe).items():
        pathway_genes = genes & universe
        overlap = top & pathway_genes
        x = len(overlap)
        if x == 0:
            continue
        m = len(pathway_genes)
        pval = float(hypergeom.sf(x - 1, n_universe, m, n_top))
        odds_num = (x + 0.5) * (n_universe - m - n_top + x + 0.5)
        odds_den = (n_top - x + 0.5) * (m - x + 0.5)
        odds_ratio = float(odds_num / odds_den) if odds_den else float("inf")
        records.append(
            {
                "library": library,
                "pathway": term,
                "pathway_clean": _clean_term(term),
                "overlap": f"{x}/{m}",
                "overlap_n": x,
                "pathway_n": m,
                "top_n": n_top,
                "pval": pval,
                "odds_ratio": odds_ratio,
                "genes": ";".join(sorted(overlap)),
            }
        )
    out = pd.DataFrame(records)
    if out.empty:
        return out
    out["fdr"] = multipletests(out["pval"].to_numpy(dtype=float), method="fdr_bh")[1]
    return out.sort_values(["fdr", "pval"], ascending=True, ignore_index=True)


def _plot_pathway_figure(rank_enrichment: pd.DataFrame, ora: pd.DataFrame, save_png: Path, save_pdf: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), dpi=220)

    ax = axes[0]
    if not rank_enrichment.empty:
        rank_plot = (
            rank_enrichment.dropna(subset=["mean_score_delta", "fdr"])
            .assign(abs_delta=lambda df: df["mean_score_delta"].abs())
            .sort_values(["fdr", "abs_delta"], ascending=[True, False])
            .head(15)
            .iloc[::-1]
        )
        colors = np.where(rank_plot["mean_score_delta"] >= 0, "#B26A2C", "#496A81")
        ax.barh(rank_plot["pathway_clean"], rank_plot["mean_score_delta"], color=colors, alpha=0.9)
        ax.axvline(0, color="#222222", lw=1)
        ax.set_xlabel("Mean signed attribution delta")
        ax.set_title("A. Rank-based enrichment from signed RNA attribution", loc="left", fontsize=12, weight="bold")
        ax.tick_params(axis="y", labelsize=7.5)
    else:
        ax.text(0.5, 0.5, "No successful rank-enrichment result", ha="center", va="center")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    if not ora.empty:
        ora_plot = (
            ora.dropna(subset=["fdr"])
            .assign(score=lambda df: -np.log10(df["fdr"].clip(lower=1e-300)))
            .sort_values(["fdr", "score"], ascending=[True, False])
            .head(15)
            .iloc[::-1]
        )
        ax.barh(ora_plot["pathway_clean"], ora_plot["score"], color="#4F6F52", alpha=0.9)
        ax.set_xlabel("-log10(FDR)")
        ax.set_title("B. ORA from top absolute-attribution genes", loc="left", fontsize=12, weight="bold")
        ax.tick_params(axis="y", labelsize=7.5)
    else:
        ax.text(0.5, 0.5, "No successful ORA result", ha="center", va="center")
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Figure 6. Pathway-level interpretation of TCGA out-of-fold RNA attributions", fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_png, dpi=300, bbox_inches="tight")
    fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="interpretability/results/tcga_oof/rna_gradient_importance.csv")
    parser.add_argument("--top_n", type=int, default=200)
    parser.add_argument("--permutations", type=int, default=1000, help="Retained for compatibility; rank enrichment is deterministic.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--libraries", nargs="*", default=DEFAULT_LIBRARIES)
    args = parser.parse_args()

    input_path = PROJECT_ROOT / args.input
    output_dir = PROJECT_ROOT / "interpretability" / "results" / "tcga_oof" / "pathway_enrichment"
    tables_dir = PROJECT_ROOT / "manuscript" / "tables"
    figures_dir = PROJECT_ROOT / "manuscript" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    importance = pd.read_csv(input_path)
    importance = importance.dropna(subset=["feature", "signed_grad_input", "abs_grad_input"]).copy()
    importance["feature"] = importance["feature"].astype(str).str.upper()
    importance = importance.drop_duplicates("feature", keep="first")

    ranking = (
        importance[["feature", "signed_grad_input"]]
        .rename(columns={"feature": "gene", "signed_grad_input": "score"})
        .sort_values("score", ascending=False)
    )
    # Avoid exact duplicate scores creating arbitrary order warnings.
    ranking["score"] = ranking["score"] + np.linspace(0, 1e-12, len(ranking))
    ranking.to_csv(output_dir / "gsea_ranking.tsv", sep="\t", index=False, header=False)

    top_genes = importance.sort_values("abs_grad_input", ascending=False)["feature"].head(args.top_n).tolist()
    background_genes = importance["feature"].tolist()
    pd.Series(top_genes, name="gene").to_csv(output_dir / f"top_{args.top_n}_genes.csv", index=False)

    status: dict[str, dict[str, str | int]] = {}
    rank_tables = []
    ora_tables = []

    for library in args.libraries:
        status[library] = {}
        try:
            gene_sets = _download_library(library)
            status[library]["available"] = "yes"
            status[library]["downloaded_gene_sets"] = len(gene_sets)
        except Exception as exc:
            status[library]["available"] = "no"
            status[library]["download_error"] = f"{type(exc).__name__}: {exc}"
            continue

        try:
            rank_df = _run_rank_enrichment(ranking, gene_sets, library)
            rank_df.to_csv(output_dir / f"rank_enrichment_{library}.csv", index=False)
            rank_tables.append(rank_df)
            status[library]["rank_enrichment"] = "ok"
            status[library]["rank_enrichment_rows"] = len(rank_df)
        except Exception as exc:
            status[library]["rank_enrichment"] = "failed"
            status[library]["rank_enrichment_error"] = f"{type(exc).__name__}: {exc}"

        try:
            ora_df = _run_ora(top_genes, background_genes, gene_sets, library)
            ora_df.to_csv(output_dir / f"ora_{library}.csv", index=False)
            ora_tables.append(ora_df)
            status[library]["ora"] = "ok"
            status[library]["ora_rows"] = len(ora_df)
        except Exception as exc:
            status[library]["ora"] = "failed"
            status[library]["ora_error"] = f"{type(exc).__name__}: {exc}"

    combined_rank = pd.concat(rank_tables, ignore_index=True) if rank_tables else pd.DataFrame()
    combined_ora = pd.concat(ora_tables, ignore_index=True) if ora_tables else pd.DataFrame()
    combined_rank.to_csv(output_dir / "combined_rank_enrichment.csv", index=False)
    combined_ora.to_csv(output_dir / "combined_ora.csv", index=False)

    with (output_dir / "pathway_enrichment_status.json").open("w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2)

    top_rank = (
        combined_rank.dropna(subset=["fdr"])
        .sort_values(["fdr", "pval"], ascending=True)
        .head(30)
        if not combined_rank.empty
        else pd.DataFrame()
    )
    top_ora = (
        combined_ora.dropna(subset=["fdr"])
        .sort_values(["fdr", "pval"], ascending=True)
        .head(30)
        if not combined_ora.empty
        else pd.DataFrame()
    )
    top_rank.to_csv(tables_dir / "table_pathway_rank_enrichment_top.csv", index=False)
    top_ora.to_csv(tables_dir / "table_pathway_ora_top.csv", index=False)
    if not top_rank.empty:
        (tables_dir / "table_pathway_rank_enrichment_top.tex").write_text(top_rank.to_latex(index=False, float_format="%.4g"), encoding="utf-8")
    if not top_ora.empty:
        (tables_dir / "table_pathway_ora_top.tex").write_text(top_ora.to_latex(index=False, float_format="%.4g"), encoding="utf-8")

    _plot_pathway_figure(
        combined_rank,
        combined_ora,
        figures_dir / "figure_6_pathway_enrichment.png",
        figures_dir / "figure_6_pathway_enrichment.pdf",
    )

    print("Status:")
    print(json.dumps(status, indent=2))
    print("\nTop rank enrichment:")
    print(top_rank.head(10).to_string(index=False) if not top_rank.empty else "No rank-enrichment results")
    print("\nTop ORA:")
    print(top_ora.head(10).to_string(index=False) if not top_ora.empty else "No ORA results")


if __name__ == "__main__":
    main()

