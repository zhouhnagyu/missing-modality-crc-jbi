"""Run TCGA cross-site transfer experiments: COAD -> READ and READ -> COAD.

This script trains source-cohort models using 5-fold CV within the source site only,
then evaluates the source-fold ensemble on the held-out target site. It is intended
as a manuscript-strengthening supplementary experiment and does not overwrite the main
TCGA 5-fold outputs.

Usage:
    python scripts/cross_site_transfer.py --config configs/default.yaml --direction all
    python scripts/cross_site_transfer.py --config configs/default.yaml --direction coad_to_read
"""
import argparse
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.tcga_dataset import TCGADataset
from evaluation.evaluate import evaluate_ensemble
from models.mmrf import MMRF
from scripts.evaluate import _annotate_dataset_counts
from trainers.trainer import MMRFTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DIRECTION_REGISTRY = {
    "coad_to_read": {"source": "TCGA-COAD", "target": "TCGA-READ"},
    "read_to_coad": {"source": "TCGA-READ", "target": "TCGA-COAD"},
}

SCENARIOS = [
    {"name": "full", "mask": [1, 1, 0, 1]},
    {"name": "rna_clin", "mask": [0, 1, 0, 1]},
    {"name": "path_clin", "mask": [1, 0, 0, 1]},
    {"name": "path_only", "mask": [1, 0, 0, 0]},
]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eligible_training_ids(dataset: TCGADataset) -> list[str]:
    eligible_ids: list[str] = []
    for sample_id in dataset.sample_ids:
        has_path = dataset._find_path_feature(sample_id) is not None
        has_rna = sample_id in dataset.rna_features
        has_clin = sample_id in dataset.clin_features
        if has_path and has_rna and has_clin:
            eligible_ids.append(sample_id)
    return eligible_ids


def _load_project_map(raw_tcga_dir: Path) -> dict[str, str]:
    metadata_path = raw_tcga_dir / "metadata" / "tcga_survival_cases.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"TCGA project metadata not found: {metadata_path}")
    df = pd.read_csv(metadata_path)
    if "sample_id" not in df.columns or "project_id" not in df.columns:
        raise ValueError(f"Expected sample_id/project_id columns in {metadata_path}")
    df["sample_id"] = df["sample_id"].astype(str).str.upper().str.replace(r"[^A-Z0-9]+", "", regex=True)
    df = df.drop_duplicates(subset="sample_id")
    return dict(zip(df["sample_id"], df["project_id"]))


def _stratified_source_folds(dataset: TCGADataset, source_ids: list[str], n_folds: int, seed: int) -> dict[str, dict[str, list[str]]]:
    try:
        from sklearn.model_selection import KFold, StratifiedKFold
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scikit-learn is required for cross-site transfer splits.") from exc

    strat_labels = []
    for sample_id in source_ids:
        event = dataset.labels[sample_id]["os_event"]
        strat_labels.append(int(torch.as_tensor(event).item()))

    if len(set(strat_labels)) > 1:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(source_ids, strat_labels)
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(source_ids)

    folds: dict[str, dict[str, list[str]]] = {}
    for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
        folds[f"fold_{fold_idx}"] = {
            "train": [source_ids[idx] for idx in train_idx],
            "val": [source_ids[idx] for idx in val_idx],
        }
    return folds


def _train_one_fold(
    fold_idx: int,
    split: dict[str, list[str]],
    base_config,
    processed_root: Path,
    direction_name: str,
) -> dict[str, float]:
    fold_config = OmegaConf.create(OmegaConf.to_container(base_config, resolve=False))
    output_dir = PROJECT_ROOT / "outputs" / "cross_site_transfer" / direction_name / f"fold_{fold_idx}"
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_config.logging.save_dir = str(output_dir)

    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        logger.info("Reusing completed fold %d from %s", fold_idx, metrics_path)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    train_dataset = TCGADataset(processed_root / "tcga", sample_ids=split["train"])
    val_dataset = TCGADataset(processed_root / "tcga", sample_ids=split["val"])

    model = MMRF(fold_config)
    trainer = MMRFTrainer(model, train_dataset, val_dataset, fold_config)

    resume_epoch = 0
    last_checkpoint = output_dir / "last_model.pt"
    if last_checkpoint.exists():
        resume_epoch = trainer.load_checkpoint(last_checkpoint)
        logger.info("Resuming %s fold %d from epoch %d", direction_name, fold_idx, resume_epoch + 1)

    best_metrics = trainer.train(int(fold_config.training.num_epochs), start_epoch=resume_epoch)
    OmegaConf.save(fold_config, output_dir / "config.yaml")
    metrics_path.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    return best_metrics


def _load_direction_models(config, direction_name: str) -> list[MMRF]:
    model_dir = PROJECT_ROOT / "outputs" / "cross_site_transfer" / direction_name
    models: list[MMRF] = []
    for fold_idx in range(int(config.data.cv_folds)):
        checkpoint_path = model_dir / f"fold_{fold_idx}" / "best_model.pt"
        if not checkpoint_path.exists():
            logger.warning("Missing checkpoint for %s fold %d: %s", direction_name, fold_idx, checkpoint_path)
            continue
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = MMRF(config)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        models.append(model)
    return models


def _run_direction(direction_name: str, config) -> None:
    processed_root = PROJECT_ROOT / Path(str(config.data.processed_dir))
    raw_tcga_dir = Path(str(config.data.omics_dirs.tcga))
    tcga_dataset = TCGADataset(processed_root / "tcga")
    eligible_ids = set(_eligible_training_ids(tcga_dataset))
    project_map = _load_project_map(raw_tcga_dir)

    source_project = DIRECTION_REGISTRY[direction_name]["source"]
    target_project = DIRECTION_REGISTRY[direction_name]["target"]
    source_ids = sorted(sample_id for sample_id in tcga_dataset.sample_ids if sample_id in eligible_ids and project_map.get(sample_id) == source_project)
    target_ids = sorted(sample_id for sample_id in tcga_dataset.sample_ids if sample_id in eligible_ids and project_map.get(sample_id) == target_project)

    if not source_ids or not target_ids:
        raise RuntimeError(f"Insufficient eligible IDs for {direction_name}: source={len(source_ids)} target={len(target_ids)}")

    logger.info("%s source=%s (%d) target=%s (%d)", direction_name, source_project, len(source_ids), target_project, len(target_ids))
    folds = _stratified_source_folds(tcga_dataset, source_ids, int(config.data.cv_folds), int(config.seed))

    fold_rows = []
    for fold_idx in range(int(config.data.cv_folds)):
        metrics = _train_one_fold(fold_idx, folds[f"fold_{fold_idx}"], config, processed_root, direction_name)
        metrics["fold"] = fold_idx
        fold_rows.append(metrics)

    results_dir = PROJECT_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(results_dir / f"{direction_name}_source_cv.csv", index=False)

    models = _load_direction_models(config, direction_name)
    if len(models) != int(config.data.cv_folds):
        raise RuntimeError(f"Expected {config.data.cv_folds} models for {direction_name}, found {len(models)}")

    target_dataset = TCGADataset(processed_root / "tcga", sample_ids=target_ids)
    scenario_rows = []
    for scenario in SCENARIOS:
        metrics = evaluate_ensemble(models, target_dataset, config, scenario=scenario, device=str(config.device))
        _annotate_dataset_counts(metrics, target_dataset)
        metrics["direction"] = direction_name
        metrics["source_project"] = source_project
        metrics["target_project"] = target_project
        metrics["scenario"] = scenario["name"]
        scenario_rows.append(metrics)

    scenario_df = pd.DataFrame(scenario_rows)
    scenario_df.to_csv(results_dir / f"{direction_name}_target_eval.csv", index=False)

    summary_row = scenario_df[scenario_df["scenario"] == "full"].copy()
    summary_row.to_csv(results_dir / f"{direction_name}_summary.csv", index=False)


def _compile_tables() -> None:
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    tables_dir = PROJECT_ROOT / "manuscript" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for direction_name in DIRECTION_REGISTRY:
        path = results_dir / f"{direction_name}_target_eval.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        logger.warning("No cross-site result files found to compile.")
        return

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(results_dir / "tcga_cross_site_transfer.csv", index=False)

    table_df = combined.copy()
    rename_map = {
        "direction": "Direction",
        "source_project": "Source",
        "target_project": "Target",
        "scenario": "Scenario",
        "n_samples": "N",
        "n_events": "Events",
        "c_index": "C_index",
        "auc_1yr": "AUC_1y",
        "auc_3yr": "AUC_3y",
        "auc_5yr": "AUC_5y",
    }
    available_columns = [column for column in rename_map if column in table_df.columns]
    table_df = table_df[available_columns].rename(columns=rename_map)
    table_df.to_csv(tables_dir / "table_tcga_cross_site_transfer.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--direction", type=str, default="all", choices=["all", *DIRECTION_REGISTRY.keys()])
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    _set_seed(int(config.seed))

    directions = list(DIRECTION_REGISTRY.keys()) if args.direction == "all" else [args.direction]
    for direction_name in directions:
        _run_direction(direction_name, config)
    _compile_tables()


if __name__ == "__main__":
    main()

