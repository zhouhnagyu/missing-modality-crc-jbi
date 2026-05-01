"""Export and visualize TCGA out-of-fold fused embeddings for JBI revision.

Outputs:
    evaluation/results/jbi_tcga_oof_embeddings.csv
    evaluation/results/jbi_tcga_embedding_structure_summary.csv
    manuscript/tables/table_jbi_embedding_structure_summary.csv
    manuscript/figures/figure_17_fused_embedding_umap.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

from datasets.tcga_dataset import TCGADataset
from datasets.base_dataset import MultimodalCRCDataset
from models.mmrf import MMRF
from scripts.train import _eligible_training_ids


def _move_to_device(data, device: torch.device):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _unpack_batch(batch: tuple):
    features, mask, labels, sample_ids = batch
    padding_mask = features.pop("path_padding_mask", None) if isinstance(features, dict) else None
    return features, mask, labels, sample_ids, padding_mask


def _risk_from_hazard(hazard: torch.Tensor) -> np.ndarray:
    return torch.sigmoid(hazard).sum(dim=1).detach().cpu().numpy()


def _load_model(config, fold: int, checkpoint_root: Path) -> MMRF:
    checkpoint = torch.load(checkpoint_root / f"fold_{fold}" / "best_model.pt", map_location="cpu", weights_only=False)
    model = MMRF(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _collect_embeddings(config, checkpoint_root: Path, scenario: dict, device: torch.device) -> pd.DataFrame:
    processed_root = Path(config.data.processed_dir)
    full_dataset = TCGADataset(processed_root / "tcga")
    eligible_ids = set(_eligible_training_ids(full_dataset, "tcga"))
    splits = json.loads((processed_root / "tcga" / "cv_splits.json").read_text(encoding="utf-8"))
    scenario_mask = torch.tensor(scenario["mask"], dtype=torch.float32).unsqueeze(0)

    rows = []
    embeddings = []
    for fold in range(int(config.data.cv_folds)):
        val_ids = [sample_id for sample_id in splits[f"fold_{fold}"]["val"] if sample_id in eligible_ids]
        dataset = TCGADataset(processed_root / "tcga", sample_ids=val_ids)
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)
        model = _load_model(config, fold, checkpoint_root).to(device)
        model.eval()
        with torch.no_grad():
            for batch in loader:
                features, real_mask, labels, sample_ids, padding_mask = _unpack_batch(batch)
                features = _move_to_device(features, device)
                real_mask = real_mask.to(device).float()
                mask = real_mask * scenario_mask.to(device)
                empty = mask.sum(dim=1) == 0
                if empty.any():
                    mask[empty] = real_mask[empty]
                if padding_mask is not None:
                    padding_mask = padding_mask.to(device)
                output = model(features, mask, padding_mask=padding_mask, available_mask=real_mask)
                h = output["h_fused"].detach().cpu().numpy()
                risk = _risk_from_hazard(output["hazard"])
                os_time = labels["os_time"].detach().cpu().numpy().reshape(-1)
                os_event = labels["os_event"].detach().cpu().numpy().reshape(-1)
                kras = labels.get("kras", torch.full((len(sample_ids),), -1)).detach().cpu().numpy().reshape(-1)
                braf = labels.get("braf", torch.full((len(sample_ids),), -1)).detach().cpu().numpy().reshape(-1)
                nras = labels.get("nras", torch.full((len(sample_ids),), -1)).detach().cpu().numpy().reshape(-1)
                for idx, sample_id in enumerate(sample_ids):
                    embeddings.append(h[idx])
                    rows.append({
                        "sample_id": sample_id,
                        "fold": fold,
                        "risk": float(risk[idx]),
                        "risk_group": "high" if risk[idx] > 0 else "low",
                        "os_time": float(os_time[idx]),
                        "os_event": int(os_event[idx]),
                        "kras": int(kras[idx]),
                        "braf": int(braf[idx]),
                        "nras": int(nras[idx]),
                    })

    df = pd.DataFrame(rows)
    embedding_array = np.vstack(embeddings)
    median_risk = float(df["risk"].median())
    df["risk_group"] = np.where(df["risk"] >= median_risk, "High risk", "Low risk")
    embedding_df = pd.DataFrame(
        embedding_array,
        columns=[f"h_{idx:03d}" for idx in range(embedding_array.shape[1])],
    )
    return pd.concat([df.reset_index(drop=True), embedding_df], axis=1)


def _embed_2d(x: np.ndarray, seed: int) -> tuple[np.ndarray, str]:
    try:
        import umap

        reducer = umap.UMAP(n_neighbors=25, min_dist=0.15, metric="euclidean", random_state=seed)
        return reducer.fit_transform(x), "UMAP"
    except Exception:
        from sklearn.manifold import TSNE

        reducer = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed)
        return reducer.fit_transform(x), "t-SNE"


def _structure_summary(df: pd.DataFrame) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from scipy.stats import spearmanr

    feature_cols = [col for col in df.columns if col.startswith("h_")]
    x = df[feature_cols].to_numpy(dtype=np.float32)
    rows = []
    risk_corr_x = spearmanr(df["umap_1"], df["risk"]).correlation
    risk_corr_y = spearmanr(df["umap_2"], df["risk"]).correlation
    rows.append({
        "analysis": "embedding_axis_risk_correlation",
        "metric": "max_abs_spearman_r",
        "value": float(max(abs(risk_corr_x), abs(risk_corr_y))),
        "n": int(len(df)),
        "note": "Maximum absolute Spearman correlation between 2D embedding axes and model risk.",
    })
    for label in ["os_event", "kras", "braf", "nras"]:
        valid = df[label] >= 0
        y = df.loc[valid, label].to_numpy(dtype=int)
        if len(np.unique(y)) < 2 or valid.sum() < 30:
            continue
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear"),
        )
        scores = cross_val_score(clf, x[valid], y, cv=cv, scoring="roc_auc")
        rows.append({
            "analysis": f"linear_probe_{label}",
            "metric": "5fold_auroc",
            "value": float(np.mean(scores)),
            "std": float(np.std(scores, ddof=1)),
            "n": int(valid.sum()),
            "positive": int(y.sum()),
            "note": "Linear probe from frozen fused embeddings; exploratory representation diagnostic.",
        })
    return pd.DataFrame(rows)


def _make_plot(df: pd.DataFrame, method_name: str, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=220)
    sc = axes[0].scatter(df["umap_1"], df["umap_2"], c=df["risk"], cmap="viridis", s=13, alpha=0.82)
    axes[0].set_title("Model risk")
    fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.04)

    colors = {"Low risk": "#2f6f73", "High risk": "#b04a3f"}
    for group, gdf in df.groupby("risk_group"):
        axes[1].scatter(gdf["umap_1"], gdf["umap_2"], s=13, alpha=0.82, label=group, color=colors.get(group))
    axes[1].set_title("Median risk group")
    axes[1].legend(frameon=False, fontsize=8)

    event_colors = {0: "#6a8caf", 1: "#d05a4e"}
    for event, gdf in df.groupby("os_event"):
        axes[2].scatter(gdf["umap_1"], gdf["umap_2"], s=13, alpha=0.82, label=f"OS event={event}", color=event_colors.get(int(event)))
    axes[2].set_title("Observed OS event")
    axes[2].legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.set_xlabel(f"{method_name} 1")
        ax.set_ylabel(f"{method_name} 2")
        ax.grid(alpha=0.18)
    fig.suptitle("Out-of-fold fused embedding structure in TCGA", y=1.03)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config = OmegaConf.load("configs/default.yaml")
    checkpoint_root = Path("outputs/ablation/full_model")
    device = torch.device("cuda" if str(config.device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    scenario = {"name": "full", "mask": [1, 1, 0, 1]}
    df = _collect_embeddings(config, checkpoint_root, scenario, device)
    feature_cols = [col for col in df.columns if col.startswith("h_")]
    xy, method_name = _embed_2d(df[feature_cols].to_numpy(dtype=np.float32), int(config.seed))
    df["umap_1"] = xy[:, 0]
    df["umap_2"] = xy[:, 1]

    results_dir = Path("evaluation/results")
    tables_dir = Path("manuscript/tables")
    figures_dir = Path("manuscript/figures")
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "jbi_tcga_oof_embeddings.csv", index=False)
    summary = _structure_summary(df)
    summary.to_csv(results_dir / "jbi_tcga_embedding_structure_summary.csv", index=False)
    summary.to_csv(tables_dir / "table_jbi_embedding_structure_summary.csv", index=False)
    _make_plot(df, method_name, figures_dir / "figure_17_fused_embedding_umap.png")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

