"""Train and evaluate missing-modality training protocols.

This script runs dedicated 5-fold TCGA training jobs with different training-time
masking strategies, then evaluates each trained model across the fixed missing
modality scenarios used in the manuscript.

Outputs:
    evaluation/results/missing_training_protocol_fold_metrics.csv
    evaluation/results/missing_training_protocol_robustness.csv
    manuscript/tables/table_missing_training_protocol_robustness.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.tcga_dataset import TCGADataset
from evaluation.evaluate import evaluate_model
from models.mmrf import MMRF
from scripts.train import _eligible_training_ids, train_fold


SCENARIOS = [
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
]

VARIANTS = {
    "full_no_mask": {"mask_strategy": "full", "mask_drop_rate": 0.0, "mask_max_drop_rate": 0.0},
    "random30": {"mask_strategy": "random", "mask_drop_rate": 0.3, "mask_max_drop_rate": 0.3},
    "random50": {"mask_strategy": "random", "mask_drop_rate": 0.5, "mask_max_drop_rate": 0.5},
    "random70": {"mask_strategy": "random", "mask_drop_rate": 0.7, "mask_max_drop_rate": 0.7},
    "curriculum": {"mask_strategy": "curriculum", "mask_drop_rate": 0.3, "mask_max_drop_rate": 0.7},
    "curriculum_existing": {"mask_strategy": "curriculum", "mask_drop_rate": 0.3, "mask_max_drop_rate": 0.7},
    "ctranspath_existing": {"mask_strategy": "curriculum", "mask_drop_rate": 0.3, "mask_max_drop_rate": 0.7},
}


def _variant_config(base_config, variant: str, output_root: Path):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}. Choices: {sorted(VARIANTS)}")
    cfg = OmegaConf.create(OmegaConf.to_container(base_config, resolve=False))
    settings = VARIANTS[variant]
    if variant in {"curriculum_existing", "ctranspath_existing"}:
        cfg.output_dir = str(Path(base_config.output_dir))
    else:
        cfg.output_dir = str(output_root / variant)
    cfg.training.mask_strategy = settings["mask_strategy"]
    cfg.training.mask_drop_rate = float(settings["mask_drop_rate"])
    cfg.training.mask_max_drop_rate = float(settings["mask_max_drop_rate"])
    cfg.logging.wandb_project = "mmrf-crc-missing-training"
    return cfg


def _load_fold_model(config, checkpoint_root: Path, fold: int) -> MMRF:
    checkpoint_path = checkpoint_root / f"fold_{fold}" / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MMRF(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _evaluate_variant(config, variant: str, checkpoint_root: Path) -> list[dict]:
    processed_root = Path(config.data.processed_dir)
    full_dataset = TCGADataset(processed_root / "tcga")
    eligible_ids = set(_eligible_training_ids(full_dataset, "tcga"))
    splits = json.loads((processed_root / "tcga" / "cv_splits.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    for fold in range(int(config.data.cv_folds)):
        val_ids = [sample_id for sample_id in splits[f"fold_{fold}"]["val"] if sample_id in eligible_ids]
        dataset = TCGADataset(processed_root / "tcga", sample_ids=val_ids)
        model = _load_fold_model(config, checkpoint_root, fold)
        for scenario in SCENARIOS:
            metrics = evaluate_model(model, dataset, scenario, config, device=str(config.device))
            metrics["variant"] = variant
            metrics["fold"] = fold
            metrics["scenario"] = scenario["name"]
            metrics["n_val"] = len(dataset)
            rows.append(metrics)
            print(
                f"{variant} fold={fold} scenario={scenario['name']} c_index={metrics.get('c_index', float('nan')):.4f}",
                flush=True,
            )
    return rows


def _summarize(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["variant", "scenario"], dropna=False)
        .agg(
            c_index_mean=("c_index", "mean"),
            c_index_std=("c_index", "std"),
            auc_1yr_mean=("auc_1yr", "mean"),
            auc_3yr_mean=("auc_3yr", "mean"),
            auc_5yr_mean=("auc_5yr", "mean"),
            kras_auroc_mean=("kras_auroc", "mean"),
            braf_auroc_mean=("braf_auroc", "mean"),
            nras_auroc_mean=("nras_auroc", "mean"),
            n_folds=("c_index", "count"),
        )
        .reset_index()
    )
    summary["os_c_index"] = summary.apply(
        lambda row: f"{row.c_index_mean:.3f} +/- {row.c_index_std:.3f}",
        axis=1,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--variants", nargs="+", default=["full_no_mask", "random30", "random50"])
    parser.add_argument("--output-root", default="outputs/missing_training")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    base_config = OmegaConf.load(args.config)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    for variant in args.variants:
        config = _variant_config(base_config, variant, output_root)
        checkpoint_root = Path(config.output_dir)
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config, checkpoint_root / "config.yaml")
        if variant in {"curriculum_existing", "ctranspath_existing"}:
            print(f"Using existing checkpoints from base config output_dir for {variant}", flush=True)
        elif not args.skip_train and not args.evaluate_only:
            for fold in range(int(config.data.cv_folds)):
                print(f"Training variant={variant} fold={fold}", flush=True)
                train_fold(fold, config)
        all_rows.extend(_evaluate_variant(config, variant, checkpoint_root))

    results_dir = Path("evaluation/results")
    tables_dir = Path("manuscript/tables")
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    new_df = pd.DataFrame(all_rows)
    fold_path = results_dir / "missing_training_protocol_fold_metrics.csv"
    if fold_path.exists():
        old_df = pd.read_csv(fold_path)
        old_df = old_df[~old_df["variant"].isin(set(args.variants))]
        new_df = pd.concat([old_df, new_df], ignore_index=True)
    new_df.to_csv(fold_path, index=False)

    summary = _summarize(new_df)
    summary.to_csv(results_dir / "missing_training_protocol_robustness.csv", index=False)
    summary.to_csv(tables_dir / "table_missing_training_protocol_robustness.csv", index=False)


if __name__ == "__main__":
    main()

