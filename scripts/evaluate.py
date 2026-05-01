"""Evaluate trained MMRF models on internal and external cohorts."""
import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cptac_dataset import CPTACDataset
from datasets.surgen_dataset import SurGenDataset
from datasets.tcga_dataset import TCGADataset
from evaluation.evaluate import evaluate_ensemble, evaluate_model
from models.mmrf import MMRF

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATASET_REGISTRY = {
    "tcga": TCGADataset,
    "cptac": CPTACDataset,
    "surgen": SurGenDataset,
}

SCENARIO_REGISTRY = {
    "tcga": [
        {"name": "full", "mask": [1, 1, 0, 1]},
        {"name": "no_path", "mask": [0, 1, 0, 1]},
        {"name": "no_rna", "mask": [1, 0, 0, 1]},
        {"name": "no_clin", "mask": [1, 1, 0, 0]},
        {"name": "path_only", "mask": [1, 0, 0, 0]},
        {"name": "path_clin", "mask": [1, 0, 0, 1]},
        {"name": "rna_clin", "mask": [0, 1, 0, 1]},
        {"name": "random_30", "mask": "random", "drop_rate": 0.3},
        {"name": "random_50", "mask": "random", "drop_rate": 0.5},
        {"name": "random_70", "mask": "random", "drop_rate": 0.7},
    ],
    "cptac": [
        {"name": "path_rna_clin", "mask": [1, 1, 0, 1]},
        {"name": "path_rna_prot_clin", "mask": [1, 1, 1, 1]},
        {"name": "path_prot_clin", "mask": [1, 0, 1, 1]},
        {"name": "path_only", "mask": [1, 0, 0, 0]},
    ],
    "surgen": [
        {"name": "wsi_only", "mask": [1, 0, 0, 0]},
    ],
}

MODALITY_ORDER = ["path", "rna", "prot", "clin"]


def _required_modalities(scenario: dict | None) -> list[str]:
    if scenario is None or scenario.get("mask") == "random":
        return []
    return [
        modality
        for modality, is_required in zip(MODALITY_ORDER, scenario["mask"])
        if int(is_required) == 1
    ]


def _has_modality(dataset, sample_id: str, modality: str) -> bool:
    if modality == "path":
        return dataset._find_path_feature(sample_id) is not None
    if modality == "rna":
        return sample_id in dataset.rna_features
    if modality == "prot":
        return sample_id in dataset.prot_features
    if modality == "clin":
        return sample_id in dataset.clin_features
    return False


def _subset_for_scenario(cohort: str, root: Path, scenario: dict | None):
    dataset_cls = DATASET_REGISTRY[cohort]
    full_dataset = dataset_cls(root)
    required = _required_modalities(scenario)
    if not required:
        return full_dataset

    sample_ids = [
        sample_id
        for sample_id in full_dataset.sample_ids
        if all(_has_modality(full_dataset, sample_id, modality) for modality in required)
    ]
    return dataset_cls(root, sample_ids=sample_ids)


def _annotate_dataset_counts(metrics: dict[str, float], dataset) -> dict[str, float]:
    metrics["n_samples"] = len(dataset)
    events = []
    for sample_id in dataset.sample_ids:
        label = dataset.labels.get(sample_id, {})
        if "os_event" in label:
            events.append(int(torch.as_tensor(label["os_event"]).item()))
    metrics["n_events"] = int(sum(events)) if events else 0
    return metrics


def _load_models(config, checkpoint_dir: Path) -> list[MMRF]:
    models = []
    expected_folds = [checkpoint_dir / f"fold_{fold}" / "best_model.pt" for fold in range(int(config.data.cv_folds))]
    checkpoint_paths = [path for path in expected_folds if path.exists()]
    if not checkpoint_paths:
        checkpoint_paths = sorted(checkpoint_dir.rglob("best_model.pt"))

    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = MMRF(config)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        models.append(model)
    if not models:
        logger.warning("No checkpoints found in %s", checkpoint_dir)
    return models


def _aggregate_metric_rows(df: pd.DataFrame, group_key: str | None = None) -> pd.DataFrame:
    numeric_cols = [col for col in df.columns if col != group_key]
    if group_key is None:
        mean_row = df[numeric_cols].mean(numeric_only=True)
        std_row = df[numeric_cols].std(numeric_only=True)
        data = {f"{col}_mean": mean_row[col] for col in mean_row.index}
        data.update({f"{col}_std": std_row[col] for col in std_row.index})
        return pd.DataFrame([data])

    grouped = df.groupby(group_key)[numeric_cols]
    mean_df = grouped.mean().add_suffix("_mean")
    std_df = grouped.std().add_suffix("_std")
    return mean_df.join(std_df).reset_index()


def _evaluate_tcga_internal(config, checkpoint_dir: Path) -> None:
    processed_root = Path(config.data.processed_dir)
    full_dataset = TCGADataset(processed_root / "tcga")
    split_path = processed_root / "tcga" / "cv_splits.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Expected CV split file at {split_path}")
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    models = _load_models(config, checkpoint_dir)
    if len(models) < int(config.data.cv_folds):
        raise FileNotFoundError("Expected one trained checkpoint per TCGA fold.")

    main_rows = []
    robustness_rows = []
    scenarios = SCENARIO_REGISTRY["tcga"]
    for fold_idx in range(int(config.data.cv_folds)):
        val_ids = splits[f"fold_{fold_idx}"]["val"]
        dataset = TCGADataset(processed_root / "tcga", sample_ids=val_ids)
        main_metrics = evaluate_model(
            models[fold_idx],
            dataset,
            scenarios[0],
            config,
            device=str(config.device),
        )
        main_metrics["fold"] = fold_idx
        main_rows.append(main_metrics)

        for scenario in scenarios:
            metrics = evaluate_model(models[fold_idx], dataset, scenario, config, device=str(config.device))
            metrics["fold"] = fold_idx
            metrics["scenario"] = scenario["name"]
            robustness_rows.append(metrics)

    results_dir = Path("evaluation/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(main_rows).to_csv(results_dir / "tcga_crossval.csv", index=False)
    _aggregate_metric_rows(pd.DataFrame(main_rows), None).to_csv(results_dir / "tcga_main.csv", index=False)
    _aggregate_metric_rows(pd.DataFrame(robustness_rows), "scenario").to_csv(
        results_dir / "tcga_robustness.csv",
        index=False,
    )


def _evaluate_external(cohort: str, config, checkpoint_dir: Path) -> None:
    cohort_root = Path(config.data.processed_dir) / cohort
    models = _load_models(config, checkpoint_dir)
    if not models:
        raise FileNotFoundError(f"No checkpoints found under {checkpoint_dir}")

    scenarios = SCENARIO_REGISTRY[cohort]
    results_dir = Path("evaluation/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    main_dataset = _subset_for_scenario(cohort, cohort_root, scenarios[0])
    main_metrics = evaluate_ensemble(
        models,
        main_dataset,
        config,
        scenario=scenarios[0],
        device=str(config.device),
    )
    _annotate_dataset_counts(main_metrics, main_dataset)
    pd.DataFrame([main_metrics]).to_csv(results_dir / f"{cohort}_main.csv", index=False)

    robustness_rows = []
    for scenario in scenarios:
        scenario_dataset = _subset_for_scenario(cohort, cohort_root, scenario)
        metrics = evaluate_ensemble(models, scenario_dataset, config, scenario=scenario, device=str(config.device))
        _annotate_dataset_counts(metrics, scenario_dataset)
        metrics["scenario"] = scenario["name"]
        robustness_rows.append(metrics)
    robustness_df = pd.DataFrame(robustness_rows)
    robustness_df.to_csv(results_dir / f"{cohort}_robustness.csv", index=False)

    if cohort == "cptac" and len(robustness_rows) >= 2:
        full_scenario = next(row for row in scenarios if row["name"] == "path_rna_prot_clin")
        no_prot_scenario = next(row for row in scenarios if row["name"] == "path_rna_clin")
        paired_dataset = _subset_for_scenario(cohort, cohort_root, full_scenario)
        full_row = evaluate_ensemble(models, paired_dataset, config, scenario=full_scenario, device=str(config.device))
        no_prot_row = evaluate_ensemble(models, paired_dataset, config, scenario=no_prot_scenario, device=str(config.device))
        _annotate_dataset_counts(full_row, paired_dataset)
        _annotate_dataset_counts(no_prot_row, paired_dataset)
        numeric_cols = [col for col in full_row.keys() if col in no_prot_row]
        contribution_rows = []
        for col in numeric_cols:
            contribution_rows.append({
                "metric": col,
                "with_proteomics": full_row[col],
                "without_proteomics": no_prot_row[col],
                "delta": full_row[col] - no_prot_row[col],
            })
        pd.DataFrame(contribution_rows).to_csv(
            results_dir / "cptac_prot_contribution.csv",
            index=False,
        )


def _evaluate_cohort(cohort: str, config, checkpoint_dir: Path) -> None:
    if cohort == "tcga":
        _evaluate_tcga_internal(config, checkpoint_dir)
        return
    _evaluate_external(cohort, config, checkpoint_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--cohort", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="outputs/")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    cohorts = ["tcga", "cptac", "surgen"] if args.cohort == "all" else [args.cohort]
    checkpoint_dir = Path(args.checkpoint_dir)
    for cohort in cohorts:
        _evaluate_cohort(cohort, config, checkpoint_dir)


if __name__ == "__main__":
    main()

