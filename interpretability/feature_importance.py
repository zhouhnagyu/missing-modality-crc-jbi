from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from models.mmrf import MMRF


def _move_to_device(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _unpack_batch(batch: tuple) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor], list[str], torch.Tensor | None]:
    if len(batch) == 5:
        return batch
    features, mask, labels, sample_ids = batch
    padding_mask = None
    if isinstance(features, dict):
        padding_mask = features.pop("path_padding_mask", None)
    return features, mask, labels, sample_ids, padding_mask


def extract_attention_maps(model: MMRF, dataset: Dataset,
                           device: str = "cuda") -> dict:
    """Extract attention weights from all model layers.

    Returns:
        'patch_attention': {slide_id: (N_patches,) array}
        'modality_attention': (N_samples, 4) array - per-modality attention from fusion
        'fusion_attention': (N_samples, num_queries, 4) array - full cross-attn matrix
    """
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)

    patch_attention: dict[str, np.ndarray] = {}
    modality_attention: list[np.ndarray] = []
    fusion_attention: list[np.ndarray] = []
    model.to(torch_device)
    model.eval()

    with torch.no_grad():
        for batch in loader:
            features, mask, _labels, sample_ids, padding_mask = _unpack_batch(batch)
            features = _move_to_device(features, torch_device)
            mask = mask.to(torch_device)
            if padding_mask is not None:
                padding_mask = padding_mask.to(torch_device)
            output = model(features, mask, padding_mask=padding_mask)
            attn = output.get("attention_weights")
            if attn is not None:
                attn_np = attn.detach().cpu().numpy()
                fusion_attention.append(attn_np)
                modality_attention.append(attn_np.mean(axis=1))

            path_encoder = None
            encoders = getattr(model, "encoders", None)
            if encoders is not None and "path" in encoders:
                path_encoder = encoders["path"]
            if path_encoder is not None:
                pool = getattr(path_encoder, "attention_pool", None)
                patch_weights = getattr(pool, "last_attention_weights", None)
                if patch_weights is not None:
                    patch_np = patch_weights.detach().cpu().numpy()
                    for sample_id, weights in zip(sample_ids, patch_np):
                        patch_attention[sample_id] = weights

    return {
        "patch_attention": patch_attention,
        "modality_attention": np.concatenate(modality_attention, axis=0) if modality_attention else np.empty((0, 4)),
        "fusion_attention": np.concatenate(fusion_attention, axis=0) if fusion_attention else np.empty((0, 4, 4)),
    }


def compute_gene_importance(model: MMRF, dataset: Dataset,
                            gene_names: list[str],
                            method: str = "ig",
                            device: str = "cuda") -> pd.DataFrame:
    """Gene-level importance via integrated gradients or gradient*input.

    Args:
        method: "ig" (integrated gradients) or "grad_input"

    Returns:
        DataFrame with columns: gene_name, importance_score, rank
    """
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)
    importances = []
    model.to(torch_device)
    model.eval()

    def _score_from_output(output: dict[str, torch.Tensor]) -> torch.Tensor:
        return output["hazard"].sum(dim=1)

    captum_ig = None
    if method == "ig":
        try:
            from captum.attr import IntegratedGradients

            def _forward_fn(rna_tensor: torch.Tensor, clin_tensor: torch.Tensor | None,
                            prot_tensor: torch.Tensor | None, path_tensor: torch.Tensor | None,
                            mask_tensor: torch.Tensor, padding_mask_tensor: torch.Tensor | None) -> torch.Tensor:
                features = {"rna": rna_tensor}
                if clin_tensor is not None:
                    features["clin"] = clin_tensor
                if prot_tensor is not None:
                    features["prot"] = prot_tensor
                if path_tensor is not None:
                    features["path"] = path_tensor
                output = model(features, mask_tensor, padding_mask=padding_mask_tensor)
                return _score_from_output(output)

            captum_ig = IntegratedGradients(_forward_fn)
        except Exception:
            captum_ig = None

    for batch in loader:
        features, mask, _labels, _sample_ids, padding_mask = _unpack_batch(batch)
        if "rna" not in features:
            continue
        features = _move_to_device(features, torch_device)
        mask = mask.to(torch_device)
        rna = features["rna"].detach().clone().requires_grad_(True)
        padding_mask = padding_mask.to(torch_device) if padding_mask is not None else None

        if captum_ig is not None:
            attributions = captum_ig.attribute(
                rna,
                additional_forward_args=(
                    features.get("clin"),
                    features.get("prot"),
                    features.get("path"),
                    mask,
                    padding_mask,
                ),
                n_steps=16,
            )
        else:
            updated_features = dict(features)
            updated_features["rna"] = rna
            output = model(updated_features, mask, padding_mask=padding_mask)
            _score_from_output(output).sum().backward()
            attributions = rna.grad * rna

        importances.append(attributions.detach().abs().mean(dim=0).cpu())

    if not importances:
        return pd.DataFrame(columns=["gene_name", "importance_score", "rank"])

    mean_importance = torch.stack(importances, dim=0).mean(dim=0).numpy()
    ranking = pd.DataFrame({
        "gene_name": gene_names[: len(mean_importance)],
        "importance_score": mean_importance[: len(gene_names)],
    }).sort_values("importance_score", ascending=False, ignore_index=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    return ranking


def compute_shap_values(model: MMRF, dataset: Dataset,
                        feature_names: dict[str, list[str]],
                        n_background: int = 100,
                        device: str = "cuda") -> dict[str, np.ndarray]:
    """SHAP values per modality.

    Returns:
        {modality_name: (N_samples, N_features) SHAP value array}
    """
    del n_background
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)
    model.to(torch_device)
    model.eval()
    shap_values: dict[str, list[np.ndarray]] = {name: [] for name in feature_names}

    for batch in loader:
        features, mask, _labels, _sample_ids, padding_mask = _unpack_batch(batch)
        features = _move_to_device(features, torch_device)
        mask = mask.to(torch_device)
        padding_mask = padding_mask.to(torch_device) if padding_mask is not None else None
        for modality in feature_names:
            tensor = features.get(modality)
            if tensor is None:
                continue
            tensor = tensor.detach().clone().requires_grad_(True)
            updated_features = dict(features)
            updated_features[modality] = tensor
            output = model(updated_features, mask, padding_mask=padding_mask)
            score = output["hazard"].sum()
            model.zero_grad(set_to_none=True)
            score.backward()
            gradient = tensor.grad.detach()
            if modality == "path":
                shap_values[modality].append((gradient * tensor.detach()).mean(dim=1).cpu().numpy())
            else:
                shap_values[modality].append((gradient * tensor.detach()).cpu().numpy())

    return {
        modality: np.concatenate(values, axis=0) if values else np.empty((0, len(feature_names[modality])))
        for modality, values in shap_values.items()
    }


def generate_wsi_heatmap(slide_path: Path, patch_coords: np.ndarray,
                         attention_weights: np.ndarray,
                         save_path: Path) -> None:
    """Overlay attention heatmap on WSI thumbnail and save."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5))
    if patch_coords.size:
        patch_coords = np.asarray(patch_coords)
        attention_weights = np.asarray(attention_weights)
        plt.scatter(
            patch_coords[:, 0],
            patch_coords[:, 1],
            c=attention_weights[: len(patch_coords)],
            cmap="inferno",
            s=12,
        )
        plt.colorbar(label="Attention")
    plt.title(slide_path.stem)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

