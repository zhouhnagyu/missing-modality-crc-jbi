"""Evaluate CTransPath-trained checkpoints on CTransPath external cohorts.

This keeps outputs separate from the original external validation files.

Outputs:
    evaluation/results/cptac_ctranspath_external.csv
    manuscript/tables/table_cptac_ctranspath_external.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate import evaluate_ensemble
from scripts.evaluate import SCENARIO_REGISTRY, _annotate_dataset_counts, _load_models, _subset_for_scenario


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ctranspath.yaml")
    parser.add_argument("--checkpoint-dir", default="outputs/ctranspath")
    parser.add_argument("--cohort", default="cptac", choices=["cptac", "surgen"])
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    cohort_root = Path(config.data.processed_dir) / args.cohort
    models = _load_models(config, Path(args.checkpoint_dir))
    rows: list[dict] = []
    for scenario in SCENARIO_REGISTRY[args.cohort]:
        dataset = _subset_for_scenario(args.cohort, cohort_root, scenario)
        metrics = evaluate_ensemble(models, dataset, config, scenario=scenario, device=str(config.device))
        _annotate_dataset_counts(metrics, dataset)
        metrics["scenario"] = scenario["name"]
        rows.append(metrics)
        print(
            f"{args.cohort} {scenario['name']} n={metrics['n_samples']} events={metrics['n_events']} "
            f"c_index={metrics.get('c_index', float('nan')):.4f}",
            flush=True,
        )

    results_dir = Path("evaluation/results")
    tables_dir = Path("manuscript/tables")
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    output = pd.DataFrame(rows)
    output.to_csv(results_dir / f"{args.cohort}_ctranspath_external.csv", index=False)
    output.to_csv(tables_dir / f"table_{args.cohort}_ctranspath_external.csv", index=False)


if __name__ == "__main__":
    main()

