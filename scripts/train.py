"""Train MMRF model.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --fold 0
    python scripts/train.py --config configs/default.yaml --fold all
"""
import argparse
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cptac_dataset import CPTACDataset
from datasets.surgen_dataset import SurGenDataset
from datasets.tcga_dataset import TCGADataset
from models.mmrf import MMRF
from trainers.trainer import MMRFTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATASET_REGISTRY = {
    "tcga": TCGADataset,
    "cptac": CPTACDataset,
    "surgen": SurGenDataset,
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_or_create_splits(dataset, split_path: Path, n_folds: int, seed: int) -> dict[str, dict[str, list[str]]]:
    if split_path.exists():
        with split_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    sample_ids = list(getattr(dataset, "sample_ids", []))
    if not sample_ids:
        raise ValueError("Dataset must expose sample_ids to create CV splits.")

    try:
        from sklearn.model_selection import KFold, StratifiedKFold
    except Exception as exc:  # pragma: no cover - sklearn is expected but optional
        raise RuntimeError("scikit-learn is required to create CV splits.") from exc

    strat_labels = []
    for sample_id in sample_ids:
        label_dict = getattr(dataset, "labels", {}).get(sample_id, {})
        event = label_dict.get("os_event")
        if isinstance(event, torch.Tensor):
            event = int(event.item())
        strat_labels.append(-1 if event is None else int(event))

    if len(set(strat_labels)) > 1 and -1 not in strat_labels:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(sample_ids, strat_labels)
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(sample_ids)

    splits: dict[str, dict[str, list[str]]] = {}
    for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
        splits[f"fold_{fold_idx}"] = {
            "train": [sample_ids[idx] for idx in train_idx],
            "val": [sample_ids[idx] for idx in val_idx],
        }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def _eligible_training_ids(dataset, cohort: str) -> list[str]:
    if cohort != "tcga":
        return list(getattr(dataset, "sample_ids", []))

    eligible_ids: list[str] = []
    for sample_id in getattr(dataset, "sample_ids", []):
        has_path = dataset._find_path_feature(sample_id) is not None
        has_rna = sample_id in dataset.rna_features
        has_clin = sample_id in dataset.clin_features
        if has_path and has_rna and has_clin:
            eligible_ids.append(sample_id)
    return eligible_ids


def train_fold(fold: int, config) -> dict:
    """Train on one CV fold. Returns best metrics."""
    cohort = str(config.data.cohorts.train)
    processed_root = Path(config.data.processed_dir)
    dataset_cls = DATASET_REGISTRY[cohort]
    full_dataset = dataset_cls(processed_root / cohort)
    eligible_ids = _eligible_training_ids(full_dataset, cohort)
    if len(eligible_ids) != len(full_dataset):
        logger.info("Restricting %s training cohort from %d to %d samples with required modalities", cohort, len(full_dataset), len(eligible_ids))
        full_dataset = dataset_cls(processed_root / cohort, sample_ids=eligible_ids)

    split_path = processed_root / cohort / "cv_splits.json"
    splits = _load_or_create_splits(full_dataset, split_path, int(config.data.cv_folds), int(config.seed))
    split = splits[f"fold_{fold}"]

    train_dataset = dataset_cls(processed_root / cohort, sample_ids=split["train"])
    val_dataset = dataset_cls(processed_root / cohort, sample_ids=split["val"])

    fold_config = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    output_dir = Path(config.output_dir) / f"fold_{fold}"
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_config.logging.save_dir = str(output_dir)
    metrics_path = output_dir / "metrics.json"

    if metrics_path.exists():
        logger.info("Fold %d already completed; reusing metrics from %s", fold, metrics_path)
        with metrics_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    model = MMRF(fold_config)
    trainer = MMRFTrainer(model, train_dataset, val_dataset, fold_config)
    resume_epoch = 0
    last_checkpoint_path = output_dir / "last_model.pt"
    if last_checkpoint_path.exists():
        resume_epoch = trainer.load_checkpoint(last_checkpoint_path)
        logger.info("Resuming fold %d from epoch %d using %s", fold, resume_epoch + 1, last_checkpoint_path)

    best_metrics = trainer.train(int(fold_config.training.num_epochs), start_epoch=resume_epoch)
    OmegaConf.save(fold_config, output_dir / "config.yaml")
    metrics_path.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    return best_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--fold", type=str, default="all")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    if args.seed is not None:
        config.seed = args.seed

    _set_seed(int(config.seed))

    if args.fold == "all":
        results = {}
        for fold in range(int(config.data.cv_folds)):
            logger.info("Training fold %d", fold)
            results[fold] = train_fold(fold, config)
        c_indices = [result["c_index"] for result in results.values() if "c_index" in result]
        if c_indices:
            logger.info("Mean C-index: %.4f", sum(c_indices) / len(c_indices))
    else:
        train_fold(int(args.fold), config)


if __name__ == "__main__":
    main()

