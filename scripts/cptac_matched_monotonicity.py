"""Evaluate modality monotonicity on a matched CPTAC subset.

This script answers a focused question for the manuscript:
on exactly the same patients with all required modalities available,
does adding a modality help, remain neutral, or degrade performance?

Usage:
    python scripts/cptac_matched_monotonicity.py --config configs/default.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cptac_dataset import CPTACDataset
from evaluation.evaluate import _run_inference
from evaluation.metrics import concordance_index, time_dependent_auc
from models.mmrf import MMRF
from scripts.evaluate import _load_models

SCENARIOS = [
    {"name": "path_only", "mask": [1, 0, 0, 0]},
    {"name": "path_prot_clin", "mask": [1, 0, 1, 1]},
    {"name": "path_rna_clin", "mask": [1, 1, 0, 1]},
    {"name": "path_rna_prot_clin", "mask": [1, 1, 1, 1]},
]

PAIRWISE_COMPARISONS = [
    ("path_only", "path_prot_clin", "Add proteomics + clinical to pathology"),
    ("path_only", "path_rna_clin", "Add RNA + clinical to pathology"),
    ("path_prot_clin", "path_rna_prot_clin", "Add RNA on top of path + prot + clin"),
    ("path_rna_clin", "path_rna_prot_clin", "Add proteomics on top of path + RNA + clin"),
]


def _matched_full_ids(dataset: CPTACDataset) -> list[str]:
    sample_ids = []
    for sample_id in dataset.sample_ids:
        has_path = dataset._find_path_feature(sample_id) is not None
        has_rna = sample_id in dataset.rna_features
        has_prot = sample_id in dataset.prot_features
        has_clin = sample_id in dataset.clin_features
        if has_path and has_rna and has_prot and has_clin:
            sample_ids.append(sample_id)
    return sorted(sample_ids)


def _scenario_predictions(models: list[MMRF], dataset: CPTACDataset, scenario: dict, device: str) -> dict[str, np.ndarray]:
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    ensemble_outputs = []
    for model in models:
        model.to(torch_device)
        ensemble_outputs.append(_run_inference(model, dataset, scenario, torch_device))

    hazards = torch.stack([output["hazard"] for output in ensemble_outputs], dim=0).mean(dim=0)
    os_time = ensemble_outputs[0]["os_time"]
    os_event = ensemble_outputs[0]["os_event"]

    c_index = concordance_index(hazards, os_time, os_event)
    aucs = time_dependent_auc(hazards, os_time, os_event, [1.0, 3.0, 5.0])
    risk = torch.sigmoid(hazards).sum(dim=1).detach().cpu().numpy()

    return {
        "risk": risk,
        "times": os_time.detach().cpu().numpy().astype(float),
        "events": os_event.detach().cpu().numpy().astype(int),
        "c_index": float(c_index),
        "auc_1yr": float(aucs.get(1.0, float("nan"))),
        "auc_3yr": float(aucs.get(3.0, float("nan"))),
        "auc_5yr": float(aucs.get(5.0, float("nan"))),
    }


def _bootstrap_metric_ci(risk: np.ndarray, times: np.ndarray, events: np.ndarray, n_bootstrap: int, seed: int) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(risk)
    c_indices = []
    auc1 = []
    auc3 = []
    auc5 = []

    for _ in range(n_bootstrap):
        indices = rng.choice(n, size=n, replace=True)
        hazard_tensor = torch.tensor(risk[indices], dtype=torch.float32).unsqueeze(-1)
        time_tensor = torch.tensor(times[indices], dtype=torch.float32)
        event_tensor = torch.tensor(events[indices], dtype=torch.float32)
        c_indices.append(concordance_index(hazard_tensor, time_tensor, event_tensor))
        aucs = time_dependent_auc(hazard_tensor, time_tensor, event_tensor, [1.0, 3.0, 5.0])
        auc1.append(float(aucs.get(1.0, float("nan"))))
        auc3.append(float(aucs.get(3.0, float("nan"))))
        auc5.append(float(aucs.get(5.0, float("nan"))))

    def _ci(values: list[float]) -> tuple[float, float]:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float("nan"), float("nan")
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "c_index": _ci(c_indices),
        "auc_1yr": _ci(auc1),
        "auc_3yr": _ci(auc3),
        "auc_5yr": _ci(auc5),
    }


def _bootstrap_delta_ci(
    risk_a: np.ndarray,
    risk_b: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(times)
    deltas = []
    for _ in range(n_bootstrap):
        indices = rng.choice(n, size=n, replace=True)
        hazard_a = torch.tensor(risk_a[indices], dtype=torch.float32).unsqueeze(-1)
        hazard_b = torch.tensor(risk_b[indices], dtype=torch.float32).unsqueeze(-1)
        time_tensor = torch.tensor(times[indices], dtype=torch.float32)
        event_tensor = torch.tensor(events[indices], dtype=torch.float32)
        ci_a = concordance_index(hazard_a, time_tensor, event_tensor)
        ci_b = concordance_index(hazard_b, time_tensor, event_tensor)
        deltas.append(ci_b - ci_a)
    arr = np.asarray(deltas, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    processed_root = PROJECT_ROOT / Path(str(config.data.processed_dir))
    checkpoint_dir = PROJECT_ROOT / Path(str(config.output_dir))
    dataset = CPTACDataset(processed_root / "cptac")
    matched_ids = _matched_full_ids(dataset)
    matched_dataset = CPTACDataset(processed_root / "cptac", sample_ids=matched_ids)
    models = _load_models(config, checkpoint_dir)
    if not models:
        raise FileNotFoundError(f"No ensemble checkpoints found in {checkpoint_dir}")

    scenario_results = {}
    summary_rows = []
    for scenario in SCENARIOS:
        result = _scenario_predictions(models, matched_dataset, scenario, str(config.device))
        ci = _bootstrap_metric_ci(
            result["risk"],
            result["times"],
            result["events"],
            n_bootstrap=int(args.bootstrap_n),
            seed=int(args.seed),
        )
        scenario_results[scenario["name"]] = result
        summary_rows.append({
            "Scenario": scenario["name"],
            "N": len(matched_ids),
            "Events": int(result["events"].sum()),
            "C_index": result["c_index"],
            "C_index_ci_low": ci["c_index"][0],
            "C_index_ci_high": ci["c_index"][1],
            "AUC_1y": result["auc_1yr"],
            "AUC_1y_ci_low": ci["auc_1yr"][0],
            "AUC_1y_ci_high": ci["auc_1yr"][1],
            "AUC_3y": result["auc_3yr"],
            "AUC_3y_ci_low": ci["auc_3yr"][0],
            "AUC_3y_ci_high": ci["auc_3yr"][1],
            "AUC_5y": result["auc_5yr"],
            "AUC_5y_ci_low": ci["auc_5yr"][0],
            "AUC_5y_ci_high": ci["auc_5yr"][1],
        })

    comparison_rows = []
    reference = next(iter(scenario_results.values()))
    times = reference["times"]
    events = reference["events"]
    for base_name, added_name, description in PAIRWISE_COMPARISONS:
        base = scenario_results[base_name]
        added = scenario_results[added_name]
        delta_c = added["c_index"] - base["c_index"]
        ci_low, ci_high = _bootstrap_delta_ci(
            base["risk"],
            added["risk"],
            times,
            events,
            n_bootstrap=int(args.bootstrap_n),
            seed=int(args.seed),
        )
        comparison_rows.append({
            "Base": base_name,
            "Added": added_name,
            "Description": description,
            "Base_C_index": base["c_index"],
            "Added_C_index": added["c_index"],
            "Delta_C_index": delta_c,
            "Delta_C_index_ci_low": ci_low,
            "Delta_C_index_ci_high": ci_high,
            "Monotonic_non_decreasing": int(delta_c >= 0.0),
        })

    results_dir = PROJECT_ROOT / "evaluation" / "results"
    tables_dir = PROJECT_ROOT / "manuscript" / "tables"
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(summary_rows).to_csv(results_dir / "cptac_matched_monotonicity.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(results_dir / "cptac_matched_monotonicity_deltas.csv", index=False)

    pd.DataFrame(summary_rows).to_csv(tables_dir / "table_cptac_matched_monotonicity.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(tables_dir / "table_cptac_matched_monotonicity_deltas.csv", index=False)

    payload = {
        "matched_n": len(matched_ids),
        "matched_events": int(reference["events"].sum()),
        "scenarios": summary_rows,
        "comparisons": comparison_rows,
    }
    (results_dir / "cptac_matched_monotonicity_summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

