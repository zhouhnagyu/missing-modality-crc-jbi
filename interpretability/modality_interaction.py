import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from evaluation.evaluate import evaluate_model
from models.mmrf import MMRF
from .feature_importance import extract_attention_maps


def modality_attention_matrix(model: MMRF, dataset: Dataset,
                              device: str = "cuda") -> np.ndarray:
    """Average cross-modal attention matrix from fusion layer.

    Returns:
        (4, 4) array - query_modality x key_modality average attention
    """
    maps = extract_attention_maps(model, dataset, device=device)
    fusion_attention = maps["fusion_attention"]
    if fusion_attention.size == 0:
        return np.zeros((4, 4), dtype=float)
    if fusion_attention.ndim == 3:
        return fusion_attention.mean(axis=0)
    return fusion_attention.mean(axis=0).mean(axis=0)


def modality_contribution(model: MMRF, dataset: Dataset,
                          device: str = "cuda") -> pd.DataFrame:
    """Quantify each modality's contribution.

    Computes:
        - info_gain: C-index(full) - C-index(without_i)
        - unique_info: C-index(only_i)
        - redundancy: sum(unique) - joint

    Returns:
        DataFrame: modality, info_gain, unique_info
    """
    config = model.config
    modality_names = list(getattr(model, "modality_names", ["path", "rna", "prot", "clin"]))
    full_score = evaluate_model(model, dataset, [1, 1, 1, 1], config, device=device)["c_index"]
    records = []
    unique_scores = []
    for idx, modality in enumerate(modality_names):
        leave_one_out = [1, 1, 1, 1]
        leave_one_out[idx] = 0
        only_one = [0, 0, 0, 0]
        only_one[idx] = 1
        loo_score = evaluate_model(model, dataset, leave_one_out, config, device=device)["c_index"]
        unique_score = evaluate_model(model, dataset, only_one, config, device=device)["c_index"]
        unique_scores.append(unique_score)
        records.append({
            "modality": modality,
            "info_gain": full_score - loo_score,
            "unique_info": unique_score,
        })
    redundancy = float(np.nansum(unique_scores) - full_score)
    contribution_df = pd.DataFrame(records)
    contribution_df["redundancy"] = redundancy
    return contribution_df


def prompt_quality_assessment(model: MMRF, dataset: Dataset,
                              device: str = "cuda") -> dict:
    """Compare real vs prompted embeddings.

    Returns:
        {
            'cosine_similarity': {modality: (N,) array},
            'tsne_coords': {modality: {'real': (N,2), 'prompted': (N,2)}},
            'prediction_correlation': {modality: float},
        }
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model.to(torch_device)
    model.eval()

    cosine_similarity: dict[str, list[np.ndarray]] = {name: [] for name in model.modality_names}
    tsne_coords: dict[str, dict[str, np.ndarray]] = {}
    prediction_correlation: dict[str, float] = {}
    real_storage: dict[str, list[np.ndarray]] = {name: [] for name in model.modality_names}
    prompt_storage: dict[str, list[np.ndarray]] = {name: [] for name in model.modality_names}
    pred_pairs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {name: [] for name in model.modality_names}

    def _unpack(batch: tuple):
        if len(batch) == 5:
            return batch
        features, mask, labels, sample_ids = batch
        padding_mask = features.pop("path_padding_mask", None) if isinstance(features, dict) else None
        return features, mask, labels, sample_ids, padding_mask

    with torch.no_grad():
        for batch in loader:
            features, mask, _labels, _sample_ids, padding_mask = _unpack(batch)
            features = {key: value.to(torch_device) for key, value in features.items()}
            mask = mask.to(torch_device)
            padding_mask = padding_mask.to(torch_device) if padding_mask is not None else None

            full_output = model(features, mask, padding_mask=padding_mask)
            full_risk = torch.sigmoid(full_output["hazard"]).sum(dim=1).detach().cpu().numpy()

            for idx, modality in enumerate(model.modality_names):
                if modality not in features:
                    continue
                drop_mask = mask.clone()
                drop_mask[:, idx] = 0
                missing_output = model(features, drop_mask, padding_mask=padding_mask)
                real_embed = full_output["embeddings"][modality].detach().cpu().numpy()
                prompt_embed = missing_output["embeddings"][modality].detach().cpu().numpy()
                real_storage[modality].append(real_embed)
                prompt_storage[modality].append(prompt_embed)
                cosine = torch.nn.functional.cosine_similarity(
                    torch.from_numpy(real_embed),
                    torch.from_numpy(prompt_embed),
                    dim=1,
                ).numpy()
                cosine_similarity[modality].append(cosine)
                pred_pairs[modality].append((
                    full_risk,
                    torch.sigmoid(missing_output["hazard"]).sum(dim=1).detach().cpu().numpy(),
                ))

    for modality in model.modality_names:
        real = np.concatenate(real_storage[modality], axis=0) if real_storage[modality] else np.empty((0, 2))
        prompted = np.concatenate(prompt_storage[modality], axis=0) if prompt_storage[modality] else np.empty((0, 2))
        if real.size and prompted.size:
            combined = np.concatenate([real, prompted], axis=0)
            try:
                from sklearn.manifold import TSNE

                coords = TSNE(n_components=2, init="random", learning_rate="auto").fit_transform(combined)
            except Exception:
                from sklearn.decomposition import PCA

                coords = PCA(n_components=2).fit_transform(combined)
            tsne_coords[modality] = {
                "real": coords[: len(real)],
                "prompted": coords[len(real):],
            }
        else:
            tsne_coords[modality] = {"real": np.empty((0, 2)), "prompted": np.empty((0, 2))}

        correlations = []
        for full_risk, prompt_risk in pred_pairs[modality]:
            if len(full_risk) > 1:
                correlations.append(np.corrcoef(full_risk, prompt_risk)[0, 1])
        prediction_correlation[modality] = float(np.nanmean(correlations)) if correlations else float("nan")

    return {
        "cosine_similarity": {
            modality: np.concatenate(values, axis=0) if values else np.empty((0,))
            for modality, values in cosine_similarity.items()
        },
        "tsne_coords": tsne_coords,
        "prediction_correlation": prediction_correlation,
    }


def sample_modality_importance(model: MMRF, dataset: Dataset,
                               device: str = "cuda") -> pd.DataFrame:
    """Per-sample modality importance via leave-one-out prediction change.

    Returns:
        DataFrame (N_samples, 4) with importance scores per modality
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model.to(torch_device)
    model.eval()

    rows = []

    def _unpack(batch: tuple):
        if len(batch) == 5:
            return batch
        features, mask, labels, sample_ids = batch
        padding_mask = features.pop("path_padding_mask", None) if isinstance(features, dict) else None
        return features, mask, labels, sample_ids, padding_mask

    with torch.no_grad():
        for batch in loader:
            features, mask, _labels, sample_ids, padding_mask = _unpack(batch)
            features = {key: value.to(torch_device) for key, value in features.items()}
            mask = mask.to(torch_device)
            padding_mask = padding_mask.to(torch_device) if padding_mask is not None else None
            full_output = model(features, mask, padding_mask=padding_mask)
            full_risk = torch.sigmoid(full_output["hazard"]).sum(dim=1)
            batch_rows = {"sample_id": sample_ids}

            for idx, modality in enumerate(model.modality_names):
                drop_mask = mask.clone()
                drop_mask[:, idx] = 0
                dropped_output = model(features, drop_mask, padding_mask=padding_mask)
                dropped_risk = torch.sigmoid(dropped_output["hazard"]).sum(dim=1)
                batch_rows[modality] = (full_risk - dropped_risk).detach().cpu().numpy()

            rows.append(pd.DataFrame(batch_rows))

    if not rows:
        return pd.DataFrame(columns=["sample_id"] + list(model.modality_names))
    return pd.concat(rows, ignore_index=True)

