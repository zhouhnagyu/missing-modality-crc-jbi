"""Robust out-of-fold interpretability for TCGA CRC models.

This script avoids explaining training predictions. Each TCGA sample is
explained only by the fold model for which that sample was held out.

Outputs:
    interpretability/results/tcga_oof/rna_gradient_importance.csv
    interpretability/results/tcga_oof/clinical_gradient_importance.csv
    interpretability/results/tcga_oof/fusion_attention_matrix.csv
    interpretability/results/tcga_oof/patch_attention_summary.csv
    manuscript/figures/figure_5_interpretability_summary.png
    manuscript/figures/figure_5_interpretability_summary.pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.tcga_dataset import TCGADataset
from evaluation.evaluate import _resolve_mask
from models.mmrf import MMRF


MODALITIES = ["path", "rna", "prot", "clin"]


def _move_to_device(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _unpack_batch(batch: tuple) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor], list[str], torch.Tensor | None]:
    features, mask, labels, sample_ids = batch
    padding_mask = None
    if isinstance(features, dict):
        padding_mask = features.pop("path_padding_mask", None)
    return features, mask, labels, sample_ids, padding_mask


def _load_fold_model(config, fold: int, checkpoint_dir: Path, device: torch.device) -> MMRF:
    checkpoint_path = checkpoint_dir / f"fold_{fold}" / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MMRF(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _feature_names(feature_path: Path, fallback_prefix: str) -> list[str]:
    payload = torch.load(feature_path, map_location="cpu")
    names = payload.get("feature_names") if isinstance(payload, dict) else None
    if names:
        return [str(name) for name in names]
    features = payload.get("features") if isinstance(payload, dict) else None
    n_features = int(features.shape[1]) if features is not None else 0
    return [f"{fallback_prefix}_{idx}" for idx in range(n_features)]


def _load_feature_frame(feature_path: Path, feature_names: list[str]) -> pd.DataFrame:
    payload = torch.load(feature_path, map_location="cpu")
    sample_ids = [TCGADataset._normalize_sample_id(sample_id) for sample_id in payload["sample_ids"]]
    features = torch.as_tensor(payload["features"], dtype=torch.float32).numpy()
    return pd.DataFrame(features, index=sample_ids, columns=feature_names)


def _risk_from_output(output: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.sigmoid(output["hazard"]).sum(dim=1)


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _run_oof_gradients(
    config,
    checkpoint_dir: Path,
    processed_dir: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splits = json.loads((processed_dir / "cv_splits.json").read_text(encoding="utf-8"))
    rna_names = _feature_names(processed_dir / "rna_features.pt", "gene")
    clin_names = _feature_names(processed_dir / "clinical_features.pt", "clinical")

    rna_abs_sum = np.zeros(len(rna_names), dtype=np.float64)
    rna_signed_sum = np.zeros(len(rna_names), dtype=np.float64)
    rna_value_sum = np.zeros(len(rna_names), dtype=np.float64)
    rna_n = 0

    clin_abs_sum = np.zeros(len(clin_names), dtype=np.float64)
    clin_signed_sum = np.zeros(len(clin_names), dtype=np.float64)
    clin_value_sum = np.zeros(len(clin_names), dtype=np.float64)
    clin_n = 0

    attention_sum = np.zeros((int(config.model.fusion.num_queries), len(MODALITIES)), dtype=np.float64)
    attention_n = 0
    patch_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    scenario = {"name": "full", "mask": [1, 1, 0, 1]}

    for fold in range(int(config.data.cv_folds)):
        model = _load_fold_model(config, fold, checkpoint_dir, device)
        dataset = TCGADataset(processed_dir, sample_ids=splits[f"fold_{fold}"]["val"])
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)

        for batch in loader:
            features, real_mask, labels, sample_ids, padding_mask = _unpack_batch(batch)
            features = _move_to_device(features, device)
            real_mask = real_mask.to(device).float()
            labels = _move_to_device(labels, device)
            padding_mask = padding_mask.to(device) if padding_mask is not None else None
            effective_mask = _resolve_mask(real_mask, scenario)

            if "rna" in features:
                features["rna"] = features["rna"].detach().clone().requires_grad_(True)
            if "clin" in features:
                features["clin"] = features["clin"].detach().clone().requires_grad_(True)

            model.zero_grad(set_to_none=True)
            output = model(features, effective_mask, padding_mask=padding_mask, available_mask=real_mask)
            risk = _risk_from_output(output)
            risk.sum().backward()

            for row_idx, sample_id in enumerate(sample_ids):
                prediction_rows.append(
                    {
                        "sample_id": sample_id,
                        "fold": fold,
                        "risk": float(risk[row_idx].detach().cpu()),
                        "os_time": float(labels["os_time"][row_idx].detach().cpu()),
                        "os_event": int(labels["os_event"][row_idx].detach().cpu()),
                    }
                )

            if "rna" in features and features["rna"].grad is not None:
                attr = (features["rna"].grad.detach() * features["rna"].detach()).cpu().numpy()
                values = features["rna"].detach().cpu().numpy()
                rna_abs_sum += np.abs(attr).sum(axis=0)
                rna_signed_sum += attr.sum(axis=0)
                rna_value_sum += values.sum(axis=0)
                rna_n += attr.shape[0]

            if "clin" in features and features["clin"].grad is not None:
                attr = (features["clin"].grad.detach() * features["clin"].detach()).cpu().numpy()
                values = features["clin"].detach().cpu().numpy()
                clin_abs_sum += np.abs(attr).sum(axis=0)
                clin_signed_sum += attr.sum(axis=0)
                clin_value_sum += values.sum(axis=0)
                clin_n += attr.shape[0]

            attn = output.get("attention_weights")
            if attn is not None:
                attn_np = attn.detach().cpu().numpy()
                attention_sum += attn_np.sum(axis=0)
                attention_n += attn_np.shape[0]

            path_encoder = model.encoders["path"] if "path" in model.encoders else None
            patch_weights = getattr(path_encoder, "last_attention_weights", None)
            if patch_weights is not None:
                patch_np = patch_weights.detach().cpu().numpy()
                for row_idx, sample_id in enumerate(sample_ids):
                    weights = patch_np[row_idx]
                    valid_n = int((~padding_mask[row_idx]).sum().detach().cpu()) if padding_mask is not None else len(weights)
                    weights = weights[:valid_n]
                    if len(weights) == 0:
                        continue
                    patch_rows.append(
                        {
                            "sample_id": sample_id,
                            "fold": fold,
                            "risk": float(risk[row_idx].detach().cpu()),
                            "n_patches": int(valid_n),
                            "max_attention": float(np.max(weights)),
                            "mean_attention": float(np.mean(weights)),
                            "top1pct_attention_mass": float(np.sort(weights)[-max(1, int(np.ceil(len(weights) * 0.01))):].sum()),
                        }
                    )

    predictions = pd.DataFrame(prediction_rows)
    predictions["sample_id_norm"] = predictions["sample_id"].map(TCGADataset._normalize_sample_id)
    risk_by_sample = predictions.set_index("sample_id_norm")["risk"]
    rna_frame = _load_feature_frame(processed_dir / "rna_features.pt", rna_names)
    clin_frame = _load_feature_frame(processed_dir / "clinical_features.pt", clin_names)

    rna_df = pd.DataFrame(
        {
            "feature": rna_names,
            "abs_grad_input": rna_abs_sum / max(rna_n, 1),
            "signed_grad_input": rna_signed_sum / max(rna_n, 1),
            "mean_value": rna_value_sum / max(rna_n, 1),
            "std_value": rna_frame.std(axis=0).to_numpy(dtype=float),
        }
    )
    rna_df["risk_correlation"] = [
        _safe_corr(rna_frame.loc[rna_frame.index.intersection(risk_by_sample.index), gene].to_numpy(dtype=float),
                   risk_by_sample.loc[rna_frame.index.intersection(risk_by_sample.index)].to_numpy(dtype=float))
        for gene in rna_names
    ]
    rna_df = rna_df.sort_values("abs_grad_input", ascending=False, ignore_index=True)
    rna_df["rank"] = np.arange(1, len(rna_df) + 1)

    clin_df = pd.DataFrame(
        {
            "feature": clin_names,
            "abs_grad_input": clin_abs_sum / max(clin_n, 1),
            "signed_grad_input": clin_signed_sum / max(clin_n, 1),
            "mean_value": clin_value_sum / max(clin_n, 1),
            "std_value": clin_frame.std(axis=0).to_numpy(dtype=float),
        }
    ).sort_values("abs_grad_input", ascending=False, ignore_index=True)
    clin_df["risk_correlation"] = [
        _safe_corr(clin_frame.loc[clin_frame.index.intersection(risk_by_sample.index), feature].to_numpy(dtype=float),
                   risk_by_sample.loc[clin_frame.index.intersection(risk_by_sample.index)].to_numpy(dtype=float))
        for feature in clin_df["feature"]
    ]
    clin_df["rank"] = np.arange(1, len(clin_df) + 1)

    attention = attention_sum / max(attention_n, 1)
    attn_df = pd.DataFrame(attention, columns=MODALITIES)
    attn_df.insert(0, "query", [f"query_{idx + 1}" for idx in range(attention.shape[0])])

    patch_df = pd.DataFrame(patch_rows)
    if not patch_df.empty:
        patch_df = patch_df.sort_values("risk", ascending=False, ignore_index=True)
    predictions.to_csv(output_dir / "oof_interpretability_predictions.csv", index=False)
    rna_df.to_csv(output_dir / "rna_gradient_importance.csv", index=False)
    clin_df.to_csv(output_dir / "clinical_gradient_importance.csv", index=False)
    attn_df.to_csv(output_dir / "fusion_attention_matrix.csv", index=False)
    patch_df.to_csv(output_dir / "patch_attention_summary.csv", index=False)

    return rna_df, clin_df, attn_df, patch_df


def _save_patch_attention_examples(
    config,
    checkpoint_dir: Path,
    processed_dir: Path,
    output_dir: Path,
    figures_dir: Path,
    patch_summary: pd.DataFrame,
    device: torch.device,
    n_examples: int = 4,
) -> None:
    splits = json.loads((processed_dir / "cv_splits.json").read_text(encoding="utf-8"))
    selected = patch_summary.head(n_examples)["sample_id"].tolist()
    if not selected:
        return

    for sample_id in selected:
        fold = next(
            fold
            for fold in range(int(config.data.cv_folds))
            if sample_id in TCGADataset(processed_dir, sample_ids=splits[f"fold_{fold}"]["val"]).sample_ids
        )
        model = _load_fold_model(config, fold, checkpoint_dir, device)
        dataset = TCGADataset(processed_dir, sample_ids=[sample_id])
        if len(dataset) == 0:
            continue
        features, real_mask, _labels, sid = dataset[0]
        path_feature = dataset._find_path_feature(sid)
        if path_feature is None:
            continue
        payload = torch.load(path_feature, map_location="cpu")
        coords = torch.as_tensor(payload.get("coords")).numpy()

        batch = dataset.collate_fn([(features, real_mask, _labels, sid)])
        batch_features, batch_mask, _batch_labels, _sample_ids, padding_mask = _unpack_batch(batch)
        batch_features = _move_to_device(batch_features, device)
        batch_mask = batch_mask.to(device).float()
        padding_mask = padding_mask.to(device) if padding_mask is not None else None
        scenario = {"name": "full", "mask": [1, 1, 0, 1]}
        effective_mask = _resolve_mask(batch_mask, scenario)
        with torch.no_grad():
            output = model(batch_features, effective_mask, padding_mask=padding_mask, available_mask=batch_mask)
            risk = float(_risk_from_output(output)[0].detach().cpu())
            weights = model.encoders["path"].last_attention_weights[0].detach().cpu().numpy()

        weights = weights[: len(coords)]
        fig, ax = plt.subplots(figsize=(5.8, 5.2), dpi=180)
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=weights, s=5, cmap="inferno", alpha=0.9)
        ax.set_title(f"{sid} patch attention\nrisk={risk:.3f}, patches={len(coords)}", fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box")
        fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04, label="Attention")
        fig.tight_layout()
        safe_id = "".join(ch if ch.isalnum() else "_" for ch in sid)
        save_path = figures_dir / f"patch_attention_{safe_id}.png"
        fig.savefig(save_path, dpi=240)
        plt.close(fig)


def _plot_figure_5(
    rna_df: pd.DataFrame,
    clin_df: pd.DataFrame,
    attn_df: pd.DataFrame,
    results_dir: Path,
    manuscript_figures: Path,
) -> None:
    robustness = pd.read_csv(PROJECT_ROOT / "manuscript" / "tables" / "table_missing_modality_degradation.csv")
    modality_drop = pd.DataFrame(
        {
            "modality_removed": ["Path", "RNA", "Clinical"],
            "delta_c_index": [
                float(robustness.loc[robustness["scenario"] == "no_path", "c_index_mean"].iloc[0])
                - float(robustness.loc[robustness["scenario"] == "full", "c_index_mean"].iloc[0]),
                float(robustness.loc[robustness["scenario"] == "no_rna", "c_index_mean"].iloc[0])
                - float(robustness.loc[robustness["scenario"] == "full", "c_index_mean"].iloc[0]),
                float(robustness.loc[robustness["scenario"] == "no_clin", "c_index_mean"].iloc[0])
                - float(robustness.loc[robustness["scenario"] == "full", "c_index_mean"].iloc[0]),
            ],
        }
    )
    modality_drop.to_csv(results_dir / "modality_drop_from_robustness.csv", index=False)

    fig = plt.figure(figsize=(13, 9), dpi=220)
    grid = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.32)

    ax = fig.add_subplot(grid[0, 0])
    top_rna = rna_df.head(15).iloc[::-1]
    ax.barh(top_rna["feature"], top_rna["abs_grad_input"], color="#B26A2C")
    ax.set_title("A. Top RNA gradient*input importance", loc="left", fontsize=12, weight="bold")
    ax.set_xlabel("Mean absolute attribution")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(grid[0, 1])
    clin_plot = clin_df.loc[clin_df["std_value"] > 1e-6].iloc[::-1]
    ax.barh(clin_plot["feature"], clin_plot["abs_grad_input"], color="#8A5A44")
    ax.set_title("B. Clinical feature attribution", loc="left", fontsize=12, weight="bold")
    ax.set_xlabel("Mean absolute attribution")
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(grid[1, 0])
    heat = attn_df.set_index("query")[MODALITIES].to_numpy(dtype=float)
    im = ax.imshow(heat, cmap="YlGnBu", vmin=0.0, vmax=max(0.6, float(np.nanmax(heat))))
    ax.set_xticks(np.arange(len(MODALITIES)))
    ax.set_xticklabels(["Path", "RNA", "Prot\n(prompt)", "Clinical"])
    ax.set_yticks(np.arange(heat.shape[0]))
    ax.set_yticklabels(attn_df["query"])
    ax.set_title("C. Mean fusion attention", loc="left", fontsize=12, weight="bold")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="#1F2A24")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = fig.add_subplot(grid[1, 1])
    colors = ["#4F6F52", "#B26A2C", "#8A5A44"]
    ax.bar(modality_drop["modality_removed"], modality_drop["delta_c_index"], color=colors, alpha=0.9)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_ylabel("Delta C-index vs full")
    ax.set_title("D. Performance impact of removing modalities", loc="left", fontsize=12, weight="bold")
    for idx, value in enumerate(modality_drop["delta_c_index"]):
        ax.text(idx, value - 0.006 if value < 0 else value + 0.006, f"{value:+.3f}", ha="center", va="top" if value < 0 else "bottom", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Figure 5. Out-of-fold interpretability of TCGA multimodal risk prediction", fontsize=14, weight="bold", y=0.98)
    fig.savefig(manuscript_figures / "figure_5_interpretability_summary.png", dpi=300, bbox_inches="tight")
    fig.savefig(manuscript_figures / "figure_5_interpretability_summary.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint_dir", type=str, default="outputs")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--skip_patch_examples", action="store_true")
    args = parser.parse_args()

    config = OmegaConf.load(PROJECT_ROOT / args.config)
    device = torch.device("cuda" if str(config.device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    processed_dir = PROJECT_ROOT / str(config.data.processed_dir) / "tcga"
    checkpoint_dir = PROJECT_ROOT / args.checkpoint_dir
    output_dir = PROJECT_ROOT / "interpretability" / "results" / "tcga_oof"
    figures_dir = PROJECT_ROOT / "interpretability" / "figures" / "tcga_oof"
    manuscript_figures = PROJECT_ROOT / "manuscript" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    manuscript_figures.mkdir(parents=True, exist_ok=True)

    rna_df, clin_df, attn_df, patch_df = _run_oof_gradients(
        config=config,
        checkpoint_dir=checkpoint_dir,
        processed_dir=processed_dir,
        output_dir=output_dir,
        device=device,
        batch_size=args.batch_size,
    )
    _plot_figure_5(rna_df, clin_df, attn_df, output_dir, manuscript_figures)
    if not args.skip_patch_examples:
        _save_patch_attention_examples(config, checkpoint_dir, processed_dir, output_dir, figures_dir, patch_df, device)

    print("Top RNA features:")
    print(rna_df.head(10).to_string(index=False))
    print("\nTop clinical features:")
    print(clin_df.head(10).to_string(index=False))
    print(f"\nWrote interpretability outputs to {output_dir}")


if __name__ == "__main__":
    main()

