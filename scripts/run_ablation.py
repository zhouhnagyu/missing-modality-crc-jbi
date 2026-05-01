"""Run ablation variants with lightweight config overrides."""
import argparse
import logging
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import train_fold

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ABLATIONS = [
    ("full_model", {}),
    ("no_prompt", {"model.prompt_generator.use_prompt": False}),
    ("zero_fill", {"model.prompt_generator.missing_strategy": "zero"}),
    ("mean_fill", {"model.prompt_generator.missing_strategy": "mean"}),
    (
        "masked_mean_fusion",
        {
            "model.fusion.type": "mean",
            "model.prompt_generator.use_prompt": False,
            "model.prompt_generator.missing_strategy": "zero",
        },
    ),
    ("no_align_loss", {"loss.lambda_align": 0.0}),
    ("no_recon_loss", {"loss.lambda_recon": 0.0}),
    ("random_mask_only", {"training.mask_strategy": "random"}),
    ("no_curriculum", {"training.mask_strategy": "structured"}),
    ("concat_fusion", {"model.fusion.type": "concat"}),
    (
        "mcat_like_complete_case",
        {
            "model.fusion.type": "mcat_like",
            "model.prompt_generator.use_prompt": False,
            "model.prompt_generator.missing_strategy": "zero",
            "training.mask_strategy": "full",
            "loss.lambda_align": 0.0,
            "loss.lambda_recon": 0.0,
        },
    ),
]


def _apply_overrides(config, overrides: dict) -> None:
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, merge=True)


def _parse_variants(value: str | None) -> list[tuple[str, dict]]:
    if value is None or value.strip().lower() == "all":
        return ABLATIONS

    requested = [token.strip() for token in value.split(",") if token.strip()]
    requested_set = set(requested)
    selected = [(name, overrides) for name, overrides in ABLATIONS if name in requested_set]
    missing = sorted(requested_set - {name for name, _ in selected})
    if missing:
        raise ValueError(f"Unknown ablation variant(s): {', '.join(missing)}")
    return selected


def _parse_folds(value: str, n_folds: int) -> list[int]:
    if value.strip().lower() == "all":
        return list(range(n_folds))
    folds = sorted({int(token.strip()) for token in value.split(",") if token.strip()})
    invalid = [fold for fold in folds if fold < 0 or fold >= n_folds]
    if invalid:
        raise ValueError(f"Invalid fold index/indices: {invalid}")
    return folds


def _collect_metrics(variants: list[str], folds: list[int]) -> pd.DataFrame:
    rows = []
    for variant in variants:
        for fold in folds:
            metrics_path = Path("outputs") / "ablation" / variant / f"fold_{fold}" / "metrics.json"
            if not metrics_path.exists():
                continue
            with metrics_path.open("r", encoding="utf-8") as handle:
                metrics = json.load(handle)
            metrics["variant"] = variant
            metrics["fold"] = fold
            rows.append(metrics)
    return pd.DataFrame(rows)


def _existing_completed_folds(variants: list[str], n_folds: int) -> list[int]:
    """Return all fold indices that may have completed metrics for any variant."""
    completed: set[int] = set()
    for variant in variants:
        for fold in range(n_folds):
            metrics_path = Path("outputs") / "ablation" / variant / f"fold_{fold}" / "metrics.json"
            if metrics_path.exists():
                completed.add(fold)
    return sorted(completed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--fold", type=str, default="0")
    parser.add_argument("--variants", type=str, default="all")
    parser.add_argument("--force", action="store_true", help="Remove selected variant/fold outputs before rerunning.")
    args = parser.parse_args()

    base_config = OmegaConf.load(args.config)
    selected_ablations = _parse_variants(args.variants)
    folds = _parse_folds(args.fold, int(base_config.data.cv_folds))
    selected_names = [name for name, _ in selected_ablations]

    for fold in folds:
        for name, overrides in selected_ablations:
            logger.info("Running ablation %s on fold %d", name, fold)
            config = OmegaConf.create(OmegaConf.to_container(base_config, resolve=False))
            _apply_overrides(config, overrides)
            config.output_dir = str(Path("outputs") / "ablation" / name)
            if args.force:
                fold_dir = Path(config.output_dir) / f"fold_{fold}"
                if fold_dir.exists():
                    logger.info("Force rerun requested; removing %s", fold_dir)
                    shutil.rmtree(fold_dir)
            train_fold(fold, config)

    all_names = [name for name, _ in ABLATIONS]
    all_folds = _existing_completed_folds(all_names, int(base_config.data.cv_folds))
    metrics_df = _collect_metrics(all_names, all_folds)
    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(output_dir / "tcga_ablation.csv", index=False)

    if not metrics_df.empty:
        summary_df = (
            metrics_df
            .groupby("variant")
            .agg(["mean", "std"])
        )
        summary_df.columns = [f"{column}_{stat}" for column, stat in summary_df.columns]
        summary_df = summary_df.reset_index()
        summary_df.to_csv(output_dir / "tcga_ablation_summary.csv", index=False)


if __name__ == "__main__":
    main()

