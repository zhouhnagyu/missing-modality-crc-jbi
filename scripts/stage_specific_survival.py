"""Run stage-specific TCGA survival experiments.

This script performs 5-fold cross-validation within clinically defined stage subsets
using the existing TCGA path + RNA + clinical training setup. It is designed to
strengthen the manuscript with more clinically focused CRC analyses.

Usage:
    python scripts/stage_specific_survival.py --config configs/default.yaml --subset all
    python scripts/stage_specific_survival.py --config configs/default.yaml --subset stage_i_ii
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
from evaluation.evaluate import evaluate_model
from scripts.cross_site_transfer import _eligible_training_ids
from trainers.trainer import MMRFTrainer
from models.mmrf import MMRF
from utils.clinical_utils import standardize_clinical

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SUBSET_REGISTRY = {
    "stage_i_ii": {"stages": [1.0, 2.0], "label": "Stage I-II"},
    "stage_iii_iv": {"stages": [3.0, 4.0], "label": "Stage III-IV"},
    "stage_ii_only": {"stages": [2.0], "label": "Stage II only"},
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


def _load_stage_map(raw_tcga_dir: Path) -> dict[str, float]:
    clinical_path = raw_tcga_dir / "metadata" / "clinical_cases.csv"
    if not clinical_path.exists():
        raise FileNotFoundError(f"TCGA clinical metadata not found: {clinical_path}")
    clinical_df = pd.read_csv(clinical_path)
    clinical_df = standardize_clinical(clinical_df, cohort="tcga")
    clinical_df["sample_id_norm"] = (
        clinical_df["sample_id"].astype(str).str.upper().str.replace(r"[^A-Z0-9]+", "", regex=True)
    )
    clinical_df = clinical_df.drop_duplicates(subset="sample_id_norm")
    return dict(zip(clinical_df["sample_id_norm"], clinical_df["stage"]))


def _stage_subset_ids(dataset: TCGADataset, raw_tcga_dir: Path, subset_name: str) -> list[str]:
    eligible_ids = set(_eligible_training_ids(dataset))
    stage_map = _load_stage_map(raw_tcga_dir)
    target_stages = set(SUBSET_REGISTRY[subset_name]["stages"])
    return sorted(
        sample_id
        for sample_id in dataset.sample_ids
        if sample_id in eligible_ids and stage_map.get(sample_id) in target_stages
    )


def _subset_counts(dataset: TCGADataset, sample_ids: list[str]) -> dict[str, int]:
    n_events = 0
    for sample_id in sample_ids:
        n_events += int(torch.as_tensor(dataset.labels[sample_id]["os_event"]).item())
    return {"n_samples": len(sample_ids), "n_events": n_events}


def _stratified_folds(dataset: TCGADataset, sample_ids: list[str], n_folds: int, seed: int) -> dict[str, dict[str, list[str]]]:
    try:
        from sklearn.model_selection import KFold, StratifiedKFold
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("scikit-learn is required for stage-specific CV.") from exc

    strat_labels = [int(torch.as_tensor(dataset.labels[sample_id]["os_event"]).item()) for sample_id in sample_ids]
    if len(set(strat_labels)) > 1:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(sample_ids, strat_labels)
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(sample_ids)

    folds: dict[str, dict[str, list[str]]] = {}
    for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
        folds[f"fold_{fold_idx}"] = {
            "train": [sample_ids[idx] for idx in train_idx],
            "val": [sample_ids[idx] for idx in val_idx],
        }
    return folds


def _train_stage_fold(
    fold_idx: int,
    split: dict[str, list[str]],
    base_config,
    processed_root: Path,
    subset_name: str,
) -> dict[str, float]:
    fold_config = OmegaConf.create(OmegaConf.to_container(base_config, resolve=False))
    output_dir = PROJECT_ROOT / "outputs" / "stage_specific_survival" / subset_name / f"fold_{fold_idx}"
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_config.logging.save_dir = str(output_dir)

    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        logger.info("Reusing completed %s fold %d", subset_name, fold_idx)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    train_dataset = TCGADataset(processed_root / "tcga", sample_ids=split["train"])
    val_dataset = TCGADataset(processed_root / "tcga", sample_ids=split["val"])
    model = MMRF(fold_config)
    trainer = MMRFTrainer(model, train_dataset, val_dataset, fold_config)

    resume_epoch = 0
    last_checkpoint = output_dir / "last_model.pt"
    if last_checkpoint.exists():
        resume_epoch = trainer.load_checkpoint(last_checkpoint)
        logger.info("Resuming %s fold %d from epoch %d", subset_name, fold_idx, resume_epoch + 1)

    best_metrics = trainer.train(int(fold_config.training.num_epochs), start_epoch=resume_epoch)
    OmegaConf.save(fold_config, output_dir / "config.yaml")
    metrics_path.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    return best_metrics


def _load_fold_model(base_config, subset_name: str, fold_idx: int) -> MMRF:
    checkpoint_path = PROJECT_ROOT / "outputs" / "stage_specific_survival" / subset_name / f"fold_{fold_idx}" / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MMRF(base_config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _run_subset(subset_name: str, config) -> None:
    processed_root = PROJECT_ROOT / Path(str(config.data.processed_dir))
    raw_tcga_dir = Path(str(config.data.omics_dirs.tcga))
    dataset = TCGADataset(processed_root / "tcga")
    subset_ids = _stage_subset_ids(dataset, raw_tcga_dir, subset_name)
    counts = _subset_counts(dataset, subset_ids)
    logger.info("%s: %d samples, %d events", subset_name, counts["n_samples"], counts["n_events"])

    folds = _stratified_folds(dataset, subset_ids, int(config.data.cv_folds), int(config.seed))
    fold_rows = []
    robustness_rows = []
    for fold_idx in range(int(config.data.cv_folds)):
        metrics = _train_stage_fold(fold_idx, folds[f"fold_{fold_idx}"], config, processed_root, subset_name)
        metrics["fold"] = fold_idx
        fold_rows.append(metrics)

        model = _load_fold_model(config, subset_name, fold_idx)
        val_dataset = TCGADataset(processed_root / "tcga", sample_ids=folds[f"fold_{fold_idx}"]["val"])
        for scenario in SCENARIOS:
            scenario_metrics = evaluate_model(model, val_dataset, scenario, config, device=str(config.device))
            scenario_metrics["fold"] = fold_idx
            scenario_metrics["scenario"] = scenario["name"]
            scenario_metrics["subset"] = subset_name
            scenario_metrics["n_samples"] = len(val_dataset)
            scenario_metrics["n_events"] = sum(int(torch.as_tensor(val_dataset.labels[sid]["os_event"]).item()) for sid in val_dataset.sample_ids)
            robustness_rows.append(scenario_metrics)

    results_dir = PROJECT_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(results_dir / f"{subset_name}_crossval.csv", index=False)
    pd.DataFrame(robustness_rows).to_csv(results_dir / f"{subset_name}_robustness.csv", index=False)


def _compile_tables() -> None:
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    tables_dir = PROJECT_ROOT / "manuscript" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    robustness_summary_rows = []
    for subset_name, subset_info in SUBSET_REGISTRY.items():
        cv_path = results_dir / f"{subset_name}_crossval.csv"
        robust_path = results_dir / f"{subset_name}_robustness.csv"
        if cv_path.exists():
            df = pd.read_csv(cv_path)
            summary_rows.append({
                "Subset": subset_info["label"],
                "N_folds": len(df),
                "C_index_mean": df["c_index"].mean(),
                "C_index_std": df["c_index"].std(ddof=1),
                "KRAS_AUROC_mean": df["kras_auroc"].mean() if "kras_auroc" in df.columns else float("nan"),
                "BRAF_AUROC_mean": df["braf_auroc"].mean() if "braf_auroc" in df.columns else float("nan"),
                "NRAS_AUROC_mean": df["nras_auroc"].mean() if "nras_auroc" in df.columns else float("nan"),
            })
        if robust_path.exists():
            rdf = pd.read_csv(robust_path)
            for scenario_name, scenario_df in rdf.groupby("scenario"):
                robustness_summary_rows.append({
                    "Subset": subset_info["label"],
                    "Scenario": scenario_name,
                    "C_index_mean": scenario_df["c_index"].mean(),
                    "C_index_std": scenario_df["c_index"].std(ddof=1),
                    "AUC_1y_mean": scenario_df["auc_1yr"].mean(),
                    "AUC_3y_mean": scenario_df["auc_3yr"].mean(),
                    "AUC_5y_mean": scenario_df["auc_5yr"].mean(),
                })

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(tables_dir / "table_tcga_stage_specific_survival.csv", index=False)
    if robustness_summary_rows:
        pd.DataFrame(robustness_summary_rows).to_csv(tables_dir / "table_tcga_stage_specific_robustness.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--subset", type=str, default="all", choices=["all", *SUBSET_REGISTRY.keys()])
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    _set_seed(int(config.seed))

    subsets = list(SUBSET_REGISTRY.keys()) if args.subset == "all" else [args.subset]
    for subset_name in subsets:
        _run_subset(subset_name, config)
    _compile_tables()


if __name__ == "__main__":
    main()

