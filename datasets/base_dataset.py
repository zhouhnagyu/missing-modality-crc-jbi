from pathlib import Path

import re

import pandas as pd
import torch
from torch.utils.data import Dataset


class MultimodalCRCDataset(Dataset):
    """Base multimodal CRC dataset.

    Loads preprocessed features from data/processed/{cohort}/ and returns
    a dict of feature tensors, a modality availability mask, and labels.

    Args:
        cohort: "tcga" | "cptac" | "surgen"
        data_dir: Path to data/processed/{cohort}/
        modalities: Available modality names for this cohort
        sample_ids: Optional subset of sample IDs (for CV splits)
    """

    MODALITY_INDEX = {"path": 0, "rna": 1, "prot": 2, "clin": 3}

    def __init__(
        self,
        cohort: str,
        data_dir: Path,
        modalities: list[str],
        sample_ids: list[str] | None = None,
    ) -> None:
        self.cohort = cohort
        self.data_dir = data_dir
        self.modalities = modalities

        self.rna_features = self._load_feature_table(data_dir / "rna_features.pt") if "rna" in modalities else {}
        self.prot_features = self._load_feature_table(data_dir / "prot_features.pt") if "prot" in modalities else {}
        self.clin_features = self._load_feature_table(data_dir / "clinical_features.pt") if "clin" in modalities else {}
        self.path_features = self._load_wsi_index(data_dir / "wsi_features", data_dir / "wsi_manifest.csv") if "path" in modalities else {}
        self.labels = self._load_labels(data_dir / "labels.pt")

        if self.labels:
            available_sample_ids = set(self.labels.keys())
        else:
            available_sample_ids = set()
            for feature_store in (self.rna_features, self.prot_features, self.clin_features, self.path_features):
                available_sample_ids.update(feature_store.keys())

        if sample_ids is not None:
            requested_ids = {self._normalize_sample_id(sample_id) for sample_id in sample_ids}
            self.sample_ids = [sample_id for sample_id in sorted(available_sample_ids) if sample_id in requested_ids]
        else:
            self.sample_ids = sorted(available_sample_ids)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor], str]:
        """Returns (features_dict, mask, labels_dict, sample_id)."""
        sample_id = self.sample_ids[idx]
        features: dict[str, torch.Tensor] = {}
        mask = torch.zeros(len(self.MODALITY_INDEX), dtype=torch.float32)

        path_feature_path = self._find_path_feature(sample_id)
        if "path" in self.modalities and path_feature_path is not None:
            path_payload = torch.load(path_feature_path, map_location="cpu")
            if isinstance(path_payload, dict):
                path_tensor = path_payload.get("features", path_payload.get("data"))
            else:
                path_tensor = path_payload
            features["path"] = torch.as_tensor(path_tensor, dtype=torch.float32)
            mask[self.MODALITY_INDEX["path"]] = 1.0

        if "rna" in self.modalities and sample_id in self.rna_features:
            features["rna"] = self.rna_features[sample_id].clone()
            mask[self.MODALITY_INDEX["rna"]] = 1.0

        if "prot" in self.modalities and sample_id in self.prot_features:
            features["prot"] = self.prot_features[sample_id].clone()
            mask[self.MODALITY_INDEX["prot"]] = 1.0

        if "clin" in self.modalities and sample_id in self.clin_features:
            features["clin"] = self.clin_features[sample_id].clone()
            mask[self.MODALITY_INDEX["clin"]] = 1.0

        label_dict = self.labels.get(sample_id, {})
        labels = {
            key: value.clone() if isinstance(value, torch.Tensor) else torch.tensor(value)
            for key, value in label_dict.items()
        }
        return features, mask, labels, sample_id

    @staticmethod
    def collate_fn(batch: list) -> tuple:
        """Custom collate to handle variable-length WSI patch sequences."""
        features_list, masks, labels_list, sample_ids = zip(*batch)

        batch_masks = torch.stack(masks, dim=0)
        batch_features: dict[str, torch.Tensor] = {}

        if any("path" in features for features in features_list):
            path_tensors = [features.get("path") for features in features_list]
            max_patches = max((tensor.shape[0] for tensor in path_tensors if tensor is not None), default=0)
            feature_dim = next((tensor.shape[1] for tensor in path_tensors if tensor is not None and tensor.ndim == 2), 0)
            padded = torch.zeros(len(batch), max_patches, feature_dim, dtype=torch.float32)
            padding_mask = torch.ones(len(batch), max_patches, dtype=torch.bool)
            for row_idx, tensor in enumerate(path_tensors):
                if tensor is None:
                    continue
                n_patches = tensor.shape[0]
                padded[row_idx, :n_patches] = tensor
                padding_mask[row_idx, :n_patches] = False
            batch_features["path"] = padded
            batch_features["path_padding_mask"] = padding_mask

        for modality in ("rna", "prot", "clin"):
            modality_tensors = [features.get(modality) for features in features_list]
            present_tensors = [tensor for tensor in modality_tensors if tensor is not None]
            if not present_tensors:
                continue
            feature_dim = present_tensors[0].numel()
            stacked = torch.zeros(len(batch), feature_dim, dtype=torch.float32)
            for row_idx, tensor in enumerate(modality_tensors):
                if tensor is not None:
                    stacked[row_idx] = tensor.reshape(-1)
            batch_features[modality] = stacked

        label_keys = sorted({key for labels in labels_list for key in labels.keys()})
        batch_labels: dict[str, torch.Tensor] = {}
        for key in label_keys:
            template = next(labels[key] for labels in labels_list if key in labels)
            values = [labels.get(key, torch.zeros_like(template)) for labels in labels_list]
            batch_labels[key] = torch.stack(values, dim=0)

        return batch_features, batch_masks, batch_labels, list(sample_ids)

    @staticmethod
    def _normalize_sample_id(sample_id: str) -> str:
        normalized = re.sub(r"[^A-Z0-9]+", "", str(sample_id).upper())
        if normalized.startswith("TCGA") and len(normalized) > 10:
            return normalized[:10]
        return normalized

    @classmethod
    def _load_feature_table(cls, path: Path) -> dict[str, torch.Tensor]:
        if not path.exists():
            return {}

        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict) and "sample_ids" in payload:
            sample_ids = [str(sample_id) for sample_id in payload["sample_ids"]]
            if "features" in payload:
                features = torch.as_tensor(payload["features"], dtype=torch.float32)
            elif "data" in payload:
                features = torch.as_tensor(payload["data"], dtype=torch.float32)
            else:
                raise KeyError(f"Feature file {path} is missing 'features' or 'data'")
            return {
                cls._normalize_sample_id(sample_id): features[idx].reshape(-1)
                for idx, sample_id in enumerate(sample_ids)
            }

        if isinstance(payload, pd.DataFrame):
            return {
                cls._normalize_sample_id(str(index)): torch.tensor(row.to_numpy(dtype="float32"), dtype=torch.float32)
                for index, row in payload.iterrows()
            }

        if isinstance(payload, torch.Tensor):
            raise ValueError(f"Feature file {path} does not contain sample IDs")

        raise TypeError(f"Unsupported feature payload type in {path}: {type(payload)!r}")

    @classmethod
    def _load_labels(cls, path: Path) -> dict[str, dict[str, torch.Tensor]]:
        if not path.exists():
            return {}

        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict) and "sample_ids" in payload:
            sample_ids = [str(sample_id) for sample_id in payload["sample_ids"]]
            label_keys = [key for key in payload.keys() if key != "sample_ids"]
            labels: dict[str, dict[str, torch.Tensor]] = {
                cls._normalize_sample_id(sample_id): {} for sample_id in sample_ids
            }
            for key in label_keys:
                values = torch.as_tensor(payload[key])
                for idx, sample_id in enumerate(sample_ids):
                    labels[cls._normalize_sample_id(sample_id)][key] = values[idx]
            return labels

        raise TypeError(f"Unsupported label payload type in {path}: {type(payload)!r}")

    @classmethod
    def _load_wsi_index(cls, wsi_dir: Path, manifest_path: Path) -> dict[str, Path]:
        index: dict[str, Path] = {}

        if manifest_path.exists():
            manifest = pd.read_csv(manifest_path)
            for row in manifest.to_dict(orient="records"):
                sample_id = str(row.get("sample_id") or row.get("slide_id"))
                save_path = row.get("save_path") or row.get("path_to_pt")
                if sample_id and save_path:
                    index[cls._normalize_sample_id(sample_id)] = Path(save_path)

        if wsi_dir.exists():
            for feature_path in sorted(wsi_dir.glob("*.pt")):
                stem = feature_path.stem
                index.setdefault(cls._normalize_sample_id(stem), feature_path)
        return index

    def _find_path_feature(self, sample_id: str) -> Path | None:
        if sample_id in self.path_features:
            return self.path_features[sample_id]

        for candidate_id, feature_path in self.path_features.items():
            if candidate_id.startswith(sample_id) or sample_id.startswith(candidate_id):
                return feature_path
        return None

