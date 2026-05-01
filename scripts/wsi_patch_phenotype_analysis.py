"""Cluster latent phenotypes of top-attention WSI patches in TCGA.

This script revisits TCGA out-of-fold models and collects the most highly
attended pathology patches from each patient. It then performs PCA + k-means
clustering on patch embeddings to quantify whether specific latent patch
phenotypes are enriched in high- versus low-risk patients.

The analysis is intentionally framed as model-centered latent patch phenotypes,
not pathologist-validated histologic labels.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from omegaconf import OmegaConf
from scipy.stats import fisher_exact
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.tcga_dataset import TCGADataset
from evaluation.evaluate import _resolve_mask
from scripts.robust_interpretability import _load_fold_model, _risk_from_output


def _move_to_device(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _unpack_batch(
    batch: tuple,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor], list[str], torch.Tensor | None]:
    features, mask, labels, sample_ids = batch
    padding_mask = None
    if isinstance(features, dict):
        padding_mask = features.pop("path_padding_mask", None)
    return features, mask, labels, sample_ids, padding_mask


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    out = np.full_like(pvals, np.nan, dtype=float)
    finite_mask = np.isfinite(pvals)
    finite = pvals[finite_mask]
    if finite.size == 0:
        return out
    order = np.argsort(finite)
    ranked = finite[order]
    n = len(ranked)
    adjusted = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        value = min(prev, ranked[i] * n / rank)
        adjusted[i] = value
        prev = value
    restored = np.empty(n, dtype=float)
    restored[order] = adjusted
    out[finite_mask] = restored
    return out


def _collect_top_attention_patches(
    config,
    checkpoint_dir: Path,
    processed_dir: Path,
    device: torch.device,
    batch_size: int,
    top_fraction: float,
    min_patches_per_sample: int,
    max_patches_per_sample: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    splits = json.loads((processed_dir / "cv_splits.json").read_text(encoding="utf-8"))
    scenario = {"name": "full", "mask": [1, 1, 0, 1]}
    patch_rows: list[dict[str, Any]] = []
    embeddings: list[np.ndarray] = []

    for fold in range(int(config.data.cv_folds)):
        model = _load_fold_model(config, fold, checkpoint_dir, device)
        dataset = TCGADataset(processed_dir, sample_ids=splits[f"fold_{fold}"]["val"])
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=dataset.collate_fn,
        )

        for batch in loader:
            features, real_mask, labels, sample_ids, padding_mask = _unpack_batch(batch)
            features = _move_to_device(features, device)
            real_mask = real_mask.to(device).float()
            labels = _move_to_device(labels, device)
            padding_mask = padding_mask.to(device) if padding_mask is not None else None
            effective_mask = _resolve_mask(real_mask, scenario)

            with torch.no_grad():
                output = model(
                    features,
                    effective_mask,
                    padding_mask=padding_mask,
                    available_mask=real_mask,
                )
                risk = _risk_from_output(output).detach().cpu().numpy()
                patch_weights = model.encoders["path"].last_attention_weights.detach().cpu().numpy()
                path_features = features["path"].detach().cpu().numpy()

            for row_idx, sample_id in enumerate(sample_ids):
                valid_n = (
                    int((~padding_mask[row_idx]).sum().detach().cpu())
                    if padding_mask is not None
                    else patch_weights.shape[1]
                )
                if valid_n <= 0:
                    continue
                weights = patch_weights[row_idx, :valid_n]
                embeds = path_features[row_idx, :valid_n]
                k = int(math.ceil(valid_n * top_fraction))
                k = max(min_patches_per_sample, k)
                k = min(max_patches_per_sample, k, valid_n)
                selected = np.argsort(weights)[-k:][::-1]
                feature_path = dataset._find_path_feature(sample_id)
                if feature_path is None:
                    continue

                for rank_idx, patch_idx in enumerate(selected, start=1):
                    patch_rows.append(
                        {
                            "sample_id": sample_id,
                            "fold": fold,
                            "risk": float(risk[row_idx]),
                            "os_time": float(labels["os_time"][row_idx].detach().cpu()),
                            "os_event": int(labels["os_event"][row_idx].detach().cpu()),
                            "n_patches_in_slide": int(valid_n),
                            "patch_index": int(patch_idx),
                            "attention_weight": float(weights[patch_idx]),
                            "attention_rank_within_slide": int(rank_idx),
                            "selected_top_k": int(k),
                            "path_feature_path": str(feature_path),
                        }
                    )
                    embeddings.append(embeds[patch_idx].astype(np.float32, copy=False))

    if not patch_rows:
        raise RuntimeError("No top-attention patches were collected.")
    return pd.DataFrame(patch_rows), np.vstack(embeddings)


def _cluster_patches(
    patch_df: pd.DataFrame,
    embeddings: np.ndarray,
    n_clusters: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_components = int(min(20, embeddings.shape[0] - 1, embeddings.shape[1]))
    if n_components < 2:
        raise RuntimeError("Not enough patches to perform PCA.")

    pca = PCA(n_components=n_components, random_state=random_state)
    pcs = pca.fit_transform(embeddings)
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        batch_size=1024,
        n_init=10,
    )
    cluster_raw = kmeans.fit_predict(pcs)
    cluster_centers = kmeans.cluster_centers_

    patch_df = patch_df.copy()
    patch_df["pc1"] = pcs[:, 0]
    patch_df["pc2"] = pcs[:, 1]
    patch_df["cluster_raw"] = cluster_raw
    distances = np.linalg.norm(pcs - cluster_centers[cluster_raw], axis=1)
    patch_df["distance_to_cluster_center"] = distances

    median_risk = float(patch_df[["sample_id", "risk"]].drop_duplicates()["risk"].median())
    patch_df["risk_group"] = np.where(patch_df["risk"] > median_risk, "High risk", "Low risk")

    high_total = int((patch_df["risk_group"] == "High risk").sum())
    low_total = int((patch_df["risk_group"] == "Low risk").sum())

    preliminary_rows = []
    for cluster_raw_id, sub in patch_df.groupby("cluster_raw"):
        high_count = int((sub["risk_group"] == "High risk").sum())
        low_count = int((sub["risk_group"] == "Low risk").sum())
        contingency = np.array(
            [
                [high_count, max(high_total - high_count, 0)],
                [low_count, max(low_total - low_count, 0)],
            ],
            dtype=int,
        )
        try:
            odds_ratio, fisher_p = fisher_exact(contingency)
        except Exception:
            odds_ratio, fisher_p = float("nan"), float("nan")
        high_prop = high_count / max(high_total, 1)
        low_prop = low_count / max(low_total, 1)
        log2_enrichment = float(np.log2((high_prop + 1e-6) / (low_prop + 1e-6)))
        preliminary_rows.append(
            {
                "cluster_raw": int(cluster_raw_id),
                "n_patches": int(len(sub)),
                "n_unique_samples": int(sub["sample_id"].nunique()),
                "mean_attention_weight": float(sub["attention_weight"].mean()),
                "median_attention_weight": float(sub["attention_weight"].median()),
                "mean_attention_rank_within_slide": float(sub["attention_rank_within_slide"].mean()),
                "mean_risk": float(sub["risk"].mean()),
                "high_risk_count": high_count,
                "low_risk_count": low_count,
                "high_risk_proportion": float(high_prop),
                "low_risk_proportion": float(low_prop),
                "log2_high_vs_low_enrichment": log2_enrichment,
                "odds_ratio_high_vs_low": float(odds_ratio),
                "fisher_p": float(fisher_p),
                "pc1_mean": float(sub["pc1"].mean()),
                "pc2_mean": float(sub["pc2"].mean()),
            }
        )

    ordering = (
        pd.DataFrame(preliminary_rows)
        .sort_values(
            ["log2_high_vs_low_enrichment", "mean_attention_weight"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )
    cluster_map = {int(raw): idx + 1 for idx, raw in enumerate(ordering["cluster_raw"].tolist())}
    patch_df["cluster"] = patch_df["cluster_raw"].map(cluster_map)

    summary_rows = []
    for cluster_id, sub in patch_df.groupby("cluster"):
        high_count = int((sub["risk_group"] == "High risk").sum())
        low_count = int((sub["risk_group"] == "Low risk").sum())
        contingency = np.array(
            [
                [high_count, max(high_total - high_count, 0)],
                [low_count, max(low_total - low_count, 0)],
            ],
            dtype=int,
        )
        try:
            odds_ratio, fisher_p = fisher_exact(contingency)
        except Exception:
            odds_ratio, fisher_p = float("nan"), float("nan")
        high_prop = high_count / max(high_total, 1)
        low_prop = low_count / max(low_total, 1)
        log2_enrichment = float(np.log2((high_prop + 1e-6) / (low_prop + 1e-6)))
        summary_rows.append(
            {
                "cluster": int(cluster_id),
                "n_patches": int(len(sub)),
                "n_unique_samples": int(sub["sample_id"].nunique()),
                "mean_attention_weight": float(sub["attention_weight"].mean()),
                "median_attention_weight": float(sub["attention_weight"].median()),
                "mean_attention_rank_within_slide": float(sub["attention_rank_within_slide"].mean()),
                "mean_risk": float(sub["risk"].mean()),
                "high_risk_count": high_count,
                "low_risk_count": low_count,
                "high_risk_proportion": float(high_prop),
                "low_risk_proportion": float(low_prop),
                "log2_high_vs_low_enrichment": log2_enrichment,
                "odds_ratio_high_vs_low": float(odds_ratio),
                "fisher_p": float(fisher_p),
                "pc1_mean": float(sub["pc1"].mean()),
                "pc2_mean": float(sub["pc2"].mean()),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("cluster").reset_index(drop=True)
    summary_df["fdr_bh"] = _bh_fdr(summary_df["fisher_p"].to_numpy(dtype=float))

    merged = patch_df.merge(
        summary_df[["cluster", "mean_attention_weight", "log2_high_vs_low_enrichment"]],
        on="cluster",
        how="left",
    )
    merged["representative_score"] = (
        merged["attention_weight"] / (merged["mean_attention_weight"] + 1e-8)
        - 0.15 * merged["distance_to_cluster_center"]
    )
    example_rows = []
    for cluster_id, sub in merged.groupby("cluster"):
        dominant_group = (
            sub["risk_group"].value_counts().index[0]
            if not sub["risk_group"].empty
            else "High risk"
        )
        candidate_examples = sub.loc[sub["risk_group"] == dominant_group]
        if candidate_examples.empty:
            candidate_examples = sub
        top_examples = candidate_examples.sort_values(
            ["representative_score", "attention_weight"],
            ascending=[False, False],
        ).head(3)
        for _, row in top_examples.iterrows():
            coords_payload = torch.load(row["path_feature_path"], map_location="cpu")
            coords = torch.as_tensor(coords_payload.get("coords")).numpy()
            patch_idx = int(row["patch_index"])
            coord_x = int(coords[patch_idx, 0]) if patch_idx < len(coords) else -1
            coord_y = int(coords[patch_idx, 1]) if patch_idx < len(coords) else -1
            example_rows.append(
                {
                    "cluster": int(cluster_id),
                    "sample_id": row["sample_id"],
                    "risk_group": row["risk_group"],
                    "risk": float(row["risk"]),
                    "attention_weight": float(row["attention_weight"]),
                    "attention_rank_within_slide": int(row["attention_rank_within_slide"]),
                    "patch_index": patch_idx,
                    "coord_x": coord_x,
                    "coord_y": coord_y,
                    "path_feature_path": row["path_feature_path"],
                }
            )
    examples_df = pd.DataFrame(example_rows).sort_values(["cluster", "attention_weight"], ascending=[True, False]).reset_index(drop=True)
    return patch_df, summary_df, examples_df


def _plot_figure(
    patch_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    save_png: Path,
    save_pdf: Path,
    scatter_max_points: int,
) -> None:
    palette = ["#355070", "#6D597A", "#B56576", "#E56B6F", "#EAAC8B", "#7B9E87", "#4ECDC4", "#F4A261"]
    clusters = summary_df["cluster"].tolist()
    colors = palette[: len(clusters)]
    cmap = ListedColormap(colors)

    fig = plt.figure(figsize=(14, 10), dpi=220)
    grid = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.28)

    ax = fig.add_subplot(grid[0, 0])
    if len(patch_df) > scatter_max_points:
        sampled = patch_df.sample(scatter_max_points, random_state=42)
    else:
        sampled = patch_df
    ax.scatter(
        sampled["pc1"],
        sampled["pc2"],
        c=sampled["cluster"] - 1,
        cmap=cmap,
        s=8,
        alpha=0.55,
        linewidths=0,
    )
    for _, row in summary_df.iterrows():
        ax.text(row["pc1_mean"], row["pc2_mean"], f"C{int(row['cluster'])}", fontsize=9, weight="bold", ha="center", va="center")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("A. Latent embedding map of top-attention patches", loc="left", fontsize=12, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.15)

    ax = fig.add_subplot(grid[0, 1])
    x = np.arange(len(clusters))
    width = 0.38
    ax.bar(
        x - width / 2,
        summary_df["low_risk_proportion"],
        width=width,
        color="#4F6F52",
        label="Low risk",
    )
    ax.bar(
        x + width / 2,
        summary_df["high_risk_proportion"],
        width=width,
        color="#B26A2C",
        label="High risk",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"C{cluster}" for cluster in clusters])
    ax.set_ylabel("Patch proportion within risk group")
    ax.set_title("B. Cluster composition by patient risk group", loc="left", fontsize=12, weight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(grid[1, 0])
    plot_df = summary_df.sort_values("log2_high_vs_low_enrichment")
    y = np.arange(len(plot_df))
    colors = np.where(plot_df["log2_high_vs_low_enrichment"] >= 0, "#B26A2C", "#496A81")
    ax.hlines(y, 0, plot_df["log2_high_vs_low_enrichment"], color=colors, lw=2.2)
    ax.scatter(plot_df["log2_high_vs_low_enrichment"], y, color=colors, s=45, zorder=3)
    for idx, (_, row) in enumerate(plot_df.iterrows()):
        label = f"FDR={row['fdr_bh']:.3f}" if np.isfinite(row["fdr_bh"]) else "FDR=NA"
        ax.text(
            row["log2_high_vs_low_enrichment"] + (0.03 if row["log2_high_vs_low_enrichment"] >= 0 else -0.03),
            idx,
            label,
            va="center",
            ha="left" if row["log2_high_vs_low_enrichment"] >= 0 else "right",
            fontsize=8,
        )
    ax.axvline(0, color="#222222", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"C{int(cluster)}" for cluster in plot_df["cluster"]])
    ax.set_xlabel("log2 enrichment (High risk / Low risk)")
    ax.set_title("C. Risk-enrichment of latent patch phenotypes", loc="left", fontsize=12, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.15)

    ax = fig.add_subplot(grid[1, 1])
    heat_df = summary_df.set_index("cluster")[
        [
            "mean_attention_weight",
            "mean_attention_rank_within_slide",
            "n_unique_samples",
            "mean_risk",
        ]
    ].copy()
    heat_df["mean_attention_rank_within_slide"] *= -1
    z = (heat_df - heat_df.mean()) / heat_df.std(ddof=0).replace(0, np.nan)
    z = z.fillna(0.0)
    im = ax.imshow(z.to_numpy(dtype=float), cmap="RdBu_r", aspect="auto", vmin=-2.2, vmax=2.2)
    ax.set_xticks(np.arange(z.shape[1]))
    ax.set_xticklabels(
        ["Mean\nattention", "Top-rank\npreference", "Unique\nsamples", "Mean\nrisk"],
        fontsize=9,
    )
    ax.set_yticks(np.arange(z.shape[0]))
    ax.set_yticklabels([f"C{cluster}" for cluster in z.index.tolist()])
    ax.set_title("D. Cluster-level summary profile (z-score)", loc="left", fontsize=12, weight="bold")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(j, i, f"{z.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Figure 9. Latent phenotypes of top-attention WSI patches in TCGA out-of-fold predictions",
        fontsize=14,
        weight="bold",
    )
    fig.savefig(save_png, dpi=300, bbox_inches="tight")
    fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint_dir", type=str, default="outputs")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--top_fraction", type=float, default=0.02)
    parser.add_argument("--min_patches_per_sample", type=int, default=8)
    parser.add_argument("--max_patches_per_sample", type=int, default=40)
    parser.add_argument("--n_clusters", type=int, default=6)
    parser.add_argument("--scatter_max_points", type=int, default=8000)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    config = OmegaConf.load(PROJECT_ROOT / args.config)
    device = torch.device("cuda" if str(config.device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    processed_dir = PROJECT_ROOT / str(config.data.processed_dir) / "tcga"
    checkpoint_dir = PROJECT_ROOT / args.checkpoint_dir

    results_dir = PROJECT_ROOT / "interpretability" / "results" / "tcga_oof" / "wsi_patch_phenotypes"
    tables_dir = PROJECT_ROOT / "manuscript" / "tables"
    figures_dir = PROJECT_ROOT / "manuscript" / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    patch_df, embeddings = _collect_top_attention_patches(
        config=config,
        checkpoint_dir=checkpoint_dir,
        processed_dir=processed_dir,
        device=device,
        batch_size=args.batch_size,
        top_fraction=args.top_fraction,
        min_patches_per_sample=args.min_patches_per_sample,
        max_patches_per_sample=args.max_patches_per_sample,
    )
    patch_df, summary_df, examples_df = _cluster_patches(
        patch_df=patch_df,
        embeddings=embeddings,
        n_clusters=args.n_clusters,
        random_state=args.random_state,
    )

    patch_df.to_csv(results_dir / "patch_cluster_assignments.csv", index=False)
    summary_df.to_csv(results_dir / "patch_cluster_summary.csv", index=False)
    examples_df.to_csv(results_dir / "patch_cluster_examples.csv", index=False)

    summary_df.to_csv(tables_dir / "table_wsi_patch_clusters.csv", index=False)
    examples_df.to_csv(tables_dir / "table_wsi_patch_cluster_examples.csv", index=False)
    (tables_dir / "table_wsi_patch_clusters.tex").write_text(
        summary_df.to_latex(index=False, float_format="%.4g"),
        encoding="utf-8",
    )
    (tables_dir / "table_wsi_patch_cluster_examples.tex").write_text(
        examples_df.to_latex(index=False, float_format="%.4g"),
        encoding="utf-8",
    )

    _plot_figure(
        patch_df=patch_df,
        summary_df=summary_df,
        save_png=figures_dir / "figure_9_wsi_patch_phenotypes.png",
        save_pdf=figures_dir / "figure_9_wsi_patch_phenotypes.pdf",
        scatter_max_points=args.scatter_max_points,
    )

    print("\nCluster summary:")
    print(summary_df.to_string(index=False))
    print(f"\nWrote patch-phenotype outputs to {results_dir}")


if __name__ == "__main__":
    main()

