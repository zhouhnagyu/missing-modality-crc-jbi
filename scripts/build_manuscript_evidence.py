"""Build manuscript-ready evidence tables and figures from completed runs.

This script intentionally focuses on publication evidence rather than new model
training: cohort coverage, external-validation uncertainty, missing-modality
degradation, and an explicit readiness assessment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cptac_dataset import CPTACDataset
from datasets.surgen_dataset import SurGenDataset
from datasets.tcga_dataset import TCGADataset
from evaluation.evaluate import _run_inference
from evaluation.metrics import classification_metrics, concordance_index, time_dependent_auc
from models.mmrf import MMRF
from scripts.evaluate import SCENARIO_REGISTRY, _load_models, _subset_for_scenario


MODALITIES = ("path", "rna", "prot", "clin")
SCENARIO_LABELS = {
    "full": "Full",
    "no_path": "No path",
    "no_rna": "No RNA",
    "no_clin": "No clinical",
    "path_only": "Path only",
    "path_clin": "Path + clinical",
    "rna_clin": "RNA + clinical",
    "random_30": "Random 30%",
    "random_50": "Random 50%",
    "random_70": "Random 70%",
    "path_rna_clin": "Path + RNA + clinical",
    "path_rna_prot_clin": "Path + RNA + proteomics + clinical",
    "path_prot_clin": "Path + proteomics + clinical",
}


def _fmt(value: float | int | str) -> str:
    if isinstance(value, str):
        return value
    if pd.isna(value):
        return "NA"
    return f"{float(value):.3f}"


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


def _count_intersection(dataset, required: tuple[str, ...]) -> int:
    return sum(
        all(_has_modality(dataset, sample_id, modality) for modality in required)
        for sample_id in dataset.sample_ids
    )


def _label_count(dataset, label_name: str) -> int:
    total = 0
    for sample_id in dataset.sample_ids:
        label = dataset.labels.get(sample_id, {})
        value = label.get(label_name)
        if value is None:
            continue
        scalar = torch.as_tensor(value).reshape(-1)[0].item()
        if int(scalar) != -1:
            total += 1
    return total


def _event_count(dataset) -> int:
    total = 0
    for sample_id in dataset.sample_ids:
        label = dataset.labels.get(sample_id, {})
        if "os_event" in label:
            total += int(torch.as_tensor(label["os_event"]).reshape(-1)[0].item())
    return total


def _build_table_1(processed_dir: Path, tables_dir: Path) -> pd.DataFrame:
    rows = []

    tcga = TCGADataset(processed_dir / "tcga")
    rows.append(
        {
            "cohort": "TCGA-COAD/READ",
            "role": "Training + 5-fold internal validation",
            "n_labelled": len(tcga),
            "path": _count_intersection(tcga, ("path",)),
            "rna": _count_intersection(tcga, ("rna",)),
            "proteomics": 0,
            "clinical": _count_intersection(tcga, ("clin",)),
            "path_rna_clin": _count_intersection(tcga, ("path", "rna", "clin")),
            "path_rna_prot_clin": "NA",
            "os_events": _event_count(tcga),
            "kras_labels": _label_count(tcga, "kras"),
            "braf_labels": _label_count(tcga, "braf"),
            "nras_labels": _label_count(tcga, "nras"),
            "status": "Ready",
        }
    )

    cptac = CPTACDataset(processed_dir / "cptac")
    rows.append(
        {
            "cohort": "CPTAC-COAD",
            "role": "External validation",
            "n_labelled": len(cptac),
            "path": _count_intersection(cptac, ("path",)),
            "rna": _count_intersection(cptac, ("rna",)),
            "proteomics": _count_intersection(cptac, ("prot",)),
            "clinical": _count_intersection(cptac, ("clin",)),
            "path_rna_clin": _count_intersection(cptac, ("path", "rna", "clin")),
            "path_rna_prot_clin": _count_intersection(cptac, ("path", "rna", "prot", "clin")),
            "os_events": _event_count(cptac),
            "kras_labels": _label_count(cptac, "kras"),
            "braf_labels": _label_count(cptac, "braf"),
            "nras_labels": _label_count(cptac, "nras"),
            "status": "Ready, low OS event count",
        }
    )

    surgen_dir = processed_dir / "surgen"
    if surgen_dir.exists() and (surgen_dir / "labels.pt").exists() and (surgen_dir / "wsi_manifest.csv").exists():
        surgen = SurGenDataset(surgen_dir)
        rows.append(
            {
                "cohort": "SurGen",
                "role": "External validation (WSI-only)",
                "n_labelled": len(surgen),
                "path": _count_intersection(surgen, ("path",)),
                "rna": 0,
                "proteomics": 0,
                "clinical": 0,
                "path_rna_clin": "NA",
                "path_rna_prot_clin": "NA",
                "os_events": "NA",
                "kras_labels": _label_count(surgen, "kras"),
                "braf_labels": _label_count(surgen, "braf"),
                "nras_labels": _label_count(surgen, "nras"),
                "status": f"Partial archive recovery; 5y survival labels={_label_count(surgen, 'survival_5y')}",
            }
        )
    else:
        rows.append(
            {
                "cohort": "SurGen",
                "role": "Planned external validation",
                "n_labelled": "NA",
                "path": "NA",
                "rna": "NA",
                "proteomics": "NA",
                "clinical": "NA",
                "path_rna_clin": "NA",
                "path_rna_prot_clin": "NA",
                "os_events": "NA",
                "kras_labels": "NA",
                "braf_labels": "NA",
                "nras_labels": "NA",
                "status": "Missing locally" if not surgen_dir.exists() else "Needs preprocessing",
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_1_cohort_modality_availability.csv", index=False)
    (tables_dir / "table_1_cohort_modality_availability.tex").write_text(
        table.to_latex(index=False),
        encoding="utf-8",
    )
    return table


def _ensemble_outputs(models: list[MMRF], dataset, scenario: dict, device: str) -> dict[str, torch.Tensor]:
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    outputs = []
    for model in models:
        model.to(torch_device)
        outputs.append(_run_inference(model, dataset, scenario, torch_device))

    result: dict[str, torch.Tensor] = {
        "hazard": torch.stack([output["hazard"] for output in outputs], dim=0).mean(dim=0),
    }
    if "os_time" in outputs[0]:
        result["os_time"] = outputs[0]["os_time"]
    if "os_event" in outputs[0]:
        result["os_event"] = outputs[0]["os_event"]
    if "survival_5y" in outputs[0]:
        result["survival_5y"] = outputs[0]["survival_5y"]
    for task_name in ("kras", "braf", "nras"):
        logits_key = f"{task_name}_logits"
        targets_key = f"{task_name}_targets"
        if logits_key in outputs[0]:
            result[logits_key] = torch.stack([output[logits_key] for output in outputs], dim=0).mean(dim=0)
            result[targets_key] = outputs[0][targets_key]
    return result


def _bootstrap_ci(values: list[float]) -> tuple[float, float]:
    clean = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if clean.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5))


def _bootstrap_classification_ci(
    logits: torch.Tensor,
    targets: torch.Tensor,
    n_bootstrap: int = 1000,
) -> dict[str, float | str]:
    valid = targets != -1
    logits = logits[valid]
    targets = targets[valid]
    n_valid = int(targets.numel())
    if n_valid == 0:
        return {
            "n_valid": 0,
            "accuracy": float("nan"),
            "accuracy_ci95": "NA",
            "auroc": float("nan"),
            "auroc_ci95": "NA",
            "auprc": float("nan"),
            "auprc_ci95": "NA",
            "f1_macro": float("nan"),
            "f1_macro_ci95": "NA",
        }

    point = classification_metrics(logits, targets)
    rng = np.random.default_rng(42)
    samples = {"accuracy": [], "auroc": [], "auprc": [], "f1_macro": []}
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n_valid, n_valid)
        sampled = classification_metrics(logits[indices], targets[indices])
        for key in samples:
            samples[key].append(float(sampled[key]))

    result: dict[str, float | str] = {"n_valid": n_valid}
    for key in ("accuracy", "auroc", "auprc", "f1_macro"):
        low, high = _bootstrap_ci(samples[key])
        result[key] = float(point[key])
        result[f"{key}_ci95"] = f"{low:.3f}-{high:.3f}" if np.isfinite(low) and np.isfinite(high) else "NA"
    return result


def _build_cptac_bootstrap_ci(
    config,
    processed_dir: Path,
    checkpoint_dir: Path,
    results_dir: Path,
    tables_dir: Path,
    n_bootstrap: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    models = _load_models(config, checkpoint_dir)
    rng = np.random.default_rng(seed)
    rows = []

    for scenario in SCENARIO_REGISTRY["cptac"]:
        dataset = _subset_for_scenario("cptac", processed_dir / "cptac", scenario)
        outputs = _ensemble_outputs(models, dataset, scenario, str(config.device))
        n_samples = int(outputs["os_time"].numel())
        indices = np.arange(n_samples)

        point_c = concordance_index(outputs["hazard"], outputs["os_time"], outputs["os_event"])
        point_auc = time_dependent_auc(
            outputs["hazard"],
            outputs["os_time"],
            outputs["os_event"],
            [float(t) for t in config.evaluation.eval_time_points],
        )
        boot_c: list[float] = []
        boot_auc_1: list[float] = []
        boot_auc_3: list[float] = []
        boot_auc_5: list[float] = []

        for _ in range(n_bootstrap):
            sample_idx = rng.choice(indices, size=n_samples, replace=True)
            hazard = outputs["hazard"][sample_idx]
            time = outputs["os_time"][sample_idx]
            event = outputs["os_event"][sample_idx]
            boot_c.append(concordance_index(hazard, time, event))
            auc = time_dependent_auc(hazard, time, event, [1.0, 3.0, 5.0])
            boot_auc_1.append(float(auc.get(1.0, float("nan"))))
            boot_auc_3.append(float(auc.get(3.0, float("nan"))))
            boot_auc_5.append(float(auc.get(5.0, float("nan"))))

        c_low, c_high = _bootstrap_ci(boot_c)
        a1_low, a1_high = _bootstrap_ci(boot_auc_1)
        a3_low, a3_high = _bootstrap_ci(boot_auc_3)
        a5_low, a5_high = _bootstrap_ci(boot_auc_5)
        rows.append(
            {
                "scenario": SCENARIO_LABELS.get(scenario["name"], scenario["name"]),
                "n_samples": n_samples,
                "n_events": int(outputs["os_event"].sum().item()),
                "c_index": point_c,
                "c_index_ci95": f"{c_low:.3f}-{c_high:.3f}",
                "auc_1yr": point_auc.get(1.0, float("nan")),
                "auc_1yr_ci95": f"{a1_low:.3f}-{a1_high:.3f}",
                "auc_3yr": point_auc.get(3.0, float("nan")),
                "auc_3yr_ci95": f"{a3_low:.3f}-{a3_high:.3f}",
                "auc_5yr": point_auc.get(5.0, float("nan")),
                "auc_5yr_ci95": f"{a5_low:.3f}-{a5_high:.3f}",
            }
        )

    ci_table = pd.DataFrame(rows)
    ci_table.to_csv(results_dir / "cptac_bootstrap_ci.csv", index=False)
    display = ci_table.copy()
    for column in ("c_index", "auc_1yr", "auc_3yr", "auc_5yr"):
        display[column] = display[column].map(_fmt)
    display.to_csv(tables_dir / "table_cptac_external_validation_ci.csv", index=False)
    (tables_dir / "table_cptac_external_validation_ci.tex").write_text(
        display.to_latex(index=False),
        encoding="utf-8",
    )
    return ci_table


def _build_tcga_bootstrap_ci(
    config,
    results_dir: Path,
    tables_dir: Path,
    n_bootstrap: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    predictions = pd.read_csv(results_dir / "tcga_cv_predictions.csv")
    risk = torch.tensor(predictions["risk"].to_numpy(dtype="float32"))
    time = torch.tensor(predictions["os_time"].to_numpy(dtype="float32"))
    event = torch.tensor(predictions["os_event"].to_numpy(dtype="float32"))
    eval_times = [float(t) for t in config.evaluation.eval_time_points]

    point_auc = time_dependent_auc(risk, time, event, eval_times)
    point = {
        "cohort": "TCGA-COAD/READ",
        "setting": "5-fold out-of-fold, Path + RNA + clinical",
        "n_samples": int(len(predictions)),
        "n_events": int(predictions["os_event"].sum()),
        "c_index": concordance_index(risk, time, event),
        "auc_1yr": point_auc.get(1.0, float("nan")),
        "auc_3yr": point_auc.get(3.0, float("nan")),
        "auc_5yr": point_auc.get(5.0, float("nan")),
    }

    rng = np.random.default_rng(seed)
    indices = np.arange(len(predictions))
    boot = {
        "c_index": [],
        "auc_1yr": [],
        "auc_3yr": [],
        "auc_5yr": [],
    }
    for _ in range(n_bootstrap):
        sample_idx = rng.choice(indices, size=len(indices), replace=True)
        sample_risk = risk[sample_idx]
        sample_time = time[sample_idx]
        sample_event = event[sample_idx]
        boot["c_index"].append(concordance_index(sample_risk, sample_time, sample_event))
        sample_auc = time_dependent_auc(sample_risk, sample_time, sample_event, eval_times)
        boot["auc_1yr"].append(float(sample_auc.get(1.0, float("nan"))))
        boot["auc_3yr"].append(float(sample_auc.get(3.0, float("nan"))))
        boot["auc_5yr"].append(float(sample_auc.get(5.0, float("nan"))))

    row = point.copy()
    for metric, values in boot.items():
        low, high = _bootstrap_ci(values)
        row[f"{metric}_ci95"] = f"{low:.3f}-{high:.3f}"

    table = pd.DataFrame([row])
    table.to_csv(results_dir / "tcga_bootstrap_ci.csv", index=False)
    display = table.copy()
    for column in ("c_index", "auc_1yr", "auc_3yr", "auc_5yr"):
        display[column] = display[column].map(_fmt)
    display.to_csv(tables_dir / "table_tcga_bootstrap_ci.csv", index=False)
    (tables_dir / "table_tcga_bootstrap_ci.tex").write_text(
        display.to_latex(index=False),
        encoding="utf-8",
    )
    return table


def _build_surgen_bootstrap_ci(
    config,
    processed_dir: Path,
    checkpoint_dir: Path,
    results_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    surgen_dir = processed_dir / "surgen"
    if not surgen_dir.exists():
        return pd.DataFrame()

    dataset = SurGenDataset(surgen_dir)
    if len(dataset) == 0:
        return pd.DataFrame()

    models = _load_models(config, checkpoint_dir)
    scenario = SCENARIO_REGISTRY["surgen"][0]
    outputs = _ensemble_outputs(models, dataset, scenario, str(config.device))

    rows = []
    if "survival_5y" in outputs:
        risk_scores = torch.sigmoid(outputs["hazard"]).sum(dim=1)
        survival_logits = torch.stack([-risk_scores, risk_scores], dim=1)
        surv_metrics = _bootstrap_classification_ci(
            survival_logits,
            outputs["survival_5y"].reshape(-1),
            int(config.evaluation.bootstrap_n),
        )
        rows.append(
            {
                "task": "survival_5y",
                "metric": "AUROC",
                "n_valid": int(surv_metrics["n_valid"]),
                "accuracy": _fmt(surv_metrics["accuracy"]),
                "accuracy_ci95": surv_metrics["accuracy_ci95"],
                "auroc": _fmt(surv_metrics["auroc"]),
                "auroc_ci95": surv_metrics["auroc_ci95"],
                "auprc": _fmt(surv_metrics["auprc"]),
                "auprc_ci95": surv_metrics["auprc_ci95"],
                "f1_macro": _fmt(surv_metrics["f1_macro"]),
                "f1_macro_ci95": surv_metrics["f1_macro_ci95"],
            }
        )

    for task_name in ("kras", "braf", "nras"):
        logits_key = f"{task_name}_logits"
        targets_key = f"{task_name}_targets"
        if logits_key not in outputs or targets_key not in outputs:
            continue
        task_metrics = _bootstrap_classification_ci(
            outputs[logits_key],
            outputs[targets_key].reshape(-1),
            int(config.evaluation.bootstrap_n),
        )
        rows.append(
            {
                "task": task_name,
                "metric": "AUROC",
                "n_valid": int(task_metrics["n_valid"]),
                "accuracy": _fmt(task_metrics["accuracy"]),
                "accuracy_ci95": task_metrics["accuracy_ci95"],
                "auroc": _fmt(task_metrics["auroc"]),
                "auroc_ci95": task_metrics["auroc_ci95"],
                "auprc": _fmt(task_metrics["auprc"]),
                "auprc_ci95": task_metrics["auprc_ci95"],
                "f1_macro": _fmt(task_metrics["f1_macro"]),
                "f1_macro_ci95": task_metrics["f1_macro_ci95"],
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_surgen_external_validation_ci.csv", index=False)
    table.to_csv(results_dir / "surgen_bootstrap_ci.csv", index=False)
    return table


def _build_table_2_with_ci(
    results_dir: Path,
    tables_dir: Path,
    tcga_ci: pd.DataFrame,
    cptac_ci: pd.DataFrame,
    surgen_ci: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    tcga = tcga_ci.iloc[0]
    rows.append(
        {
            "cohort": "TCGA-COAD/READ",
            "setting": "5-fold CV, Path + RNA + clinical",
            "n_samples": int(tcga["n_samples"]),
            "n_events": int(tcga["n_events"]),
            "os_c_index": _fmt(tcga["c_index"]),
            "os_c_index_ci95": tcga["c_index_ci95"],
            "auc_1yr": _fmt(tcga["auc_1yr"]),
            "auc_1yr_ci95": tcga["auc_1yr_ci95"],
            "auc_3yr": _fmt(tcga["auc_3yr"]),
            "auc_3yr_ci95": tcga["auc_3yr_ci95"],
            "auc_5yr": _fmt(tcga["auc_5yr"]),
            "auc_5yr_ci95": tcga["auc_5yr_ci95"],
            "note": "Primary internal validation",
        }
    )

    cptac = cptac_ci.loc[cptac_ci["scenario"] == "Path + RNA + clinical"].iloc[0]
    rows.append(
        {
            "cohort": "CPTAC-COAD",
            "setting": "External, Path + RNA + clinical",
            "n_samples": int(cptac["n_samples"]),
            "n_events": int(cptac["n_events"]),
            "os_c_index": _fmt(cptac["c_index"]),
            "os_c_index_ci95": cptac["c_index_ci95"],
            "auc_1yr": _fmt(cptac["auc_1yr"]),
            "auc_1yr_ci95": cptac["auc_1yr_ci95"],
            "auc_3yr": _fmt(cptac["auc_3yr"]),
            "auc_3yr_ci95": cptac["auc_3yr_ci95"],
            "auc_5yr": _fmt(cptac["auc_5yr"]),
            "auc_5yr_ci95": cptac["auc_5yr_ci95"],
            "note": "External inference only; low event count",
        }
    )

    if not surgen_ci.empty and "survival_5y" in surgen_ci["task"].values:
        surgen = surgen_ci.loc[surgen_ci["task"] == "survival_5y"].iloc[0]
        rows.append(
            {
                "cohort": "SurGen",
                "setting": "External, WSI-only 5-year survival",
                "n_samples": int(surgen["n_valid"]),
                "n_events": "NA",
                "os_c_index": "NA",
                "os_c_index_ci95": "NA",
                "auc_1yr": "NA",
                "auc_1yr_ci95": "NA",
                "auc_3yr": "NA",
                "auc_3yr_ci95": "NA",
                "auc_5yr": "NA",
                "auc_5yr_ci95": "NA",
                "note": f"5y-survival AUROC {surgen['auroc']} ({surgen['auroc_ci95']}); partial recovered embedding archive",
            }
        )
    else:
        rows.append(
            {
                "cohort": "SurGen",
                "setting": "External validation",
                "n_samples": "NA",
                "n_events": "NA",
                "os_c_index": "NA",
                "os_c_index_ci95": "NA",
                "auc_1yr": "NA",
                "auc_1yr_ci95": "NA",
                "auc_3yr": "NA",
                "auc_3yr_ci95": "NA",
                "auc_5yr": "NA",
                "auc_5yr_ci95": "NA",
                "note": "Raw/processed data not present on this machine",
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_2_main_results.csv", index=False)
    table.to_csv(results_dir / "summary_table.csv", index=False)
    (tables_dir / "table_2_main_results.tex").write_text(
        table.to_latex(index=False),
        encoding="utf-8",
    )
    return table


def _build_missing_modality_figure(results_dir: Path, figures_dir: Path, tables_dir: Path) -> pd.DataFrame:
    robustness = pd.read_csv(results_dir / "tcga_robustness.csv")
    scenario_order = [
        "full",
        "no_path",
        "no_rna",
        "no_clin",
        "path_clin",
        "rna_clin",
        "path_only",
        "random_30",
        "random_50",
        "random_70",
    ]
    rows = []
    for scenario in scenario_order:
        row = robustness.loc[robustness["scenario"] == scenario]
        if row.empty:
            continue
        row = row.iloc[0]
        rows.append(
            {
                "scenario": scenario,
                "display": SCENARIO_LABELS.get(scenario, scenario),
                "c_index_mean": float(row["c_index_mean"]),
                "c_index_std": float(row.get("c_index_std", float("nan"))),
                "auc_1yr_mean": float(row.get("auc_1yr_mean", float("nan"))),
                "auc_3yr_mean": float(row.get("auc_3yr_mean", float("nan"))),
                "auc_5yr_mean": float(row.get("auc_5yr_mean", float("nan"))),
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_missing_modality_degradation.csv", index=False)

    plt.figure(figsize=(9, 4.8))
    x = np.arange(len(table))
    y = table["c_index_mean"].to_numpy()
    err = table["c_index_std"].fillna(0.0).to_numpy()
    colors = ["#214E34" if name == "Full" else "#A65E2E" if "Random" in name else "#496A81" for name in table["display"]]
    plt.bar(x, y, yerr=err, color=colors, alpha=0.92, capsize=4)
    plt.axhline(0.5, color="#555555", linestyle="--", linewidth=1, label="Chance level")
    plt.xticks(x, table["display"], rotation=35, ha="right")
    plt.ylabel("OS C-index")
    plt.ylim(0.35, max(0.85, float(np.nanmax(y + err)) + 0.05))
    plt.title("TCGA Missing-Modality Degradation")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figures_dir / "figure_3_missing_modality_degradation.png", dpi=300)
    plt.close()
    return table


def _build_readiness_assessment(results_dir: Path, tables_dir: Path) -> pd.DataFrame:
    tcga_surv = pd.read_csv(results_dir / "tcga_survival_metrics.csv").iloc[0]
    cptac = pd.read_csv(results_dir / "cptac_main.csv").iloc[0]
    ablation = pd.read_csv(results_dir / "tcga_ablation_paired_stats.csv")
    delta_col = "delta_vs_full_mean" if "delta_vs_full_mean" in ablation.columns else "mean_delta_c_index"
    concat_delta = ablation.loc[ablation["variant"] == "concat_fusion", delta_col]
    concat_delta_text = f"{float(concat_delta.iloc[0]):+.3f}" if not concat_delta.empty else "NA"

    rows = [
        {
            "claim": "TCGA internal OS prediction is usable as the primary result",
            "status": "Main text",
            "evidence": f"C-index {_fmt(tcga_surv['c_index'])}; 1/3/5-year AUC {_fmt(tcga_surv['auc_1yr'])}/{_fmt(tcga_surv['auc_3yr'])}/{_fmt(tcga_surv['auc_5yr'])}",
            "recommended_wording": "The model achieved moderate internal prognostic performance in TCGA.",
        },
        {
            "claim": "The framework supports realistic missing-modality inference",
            "status": "Main text",
            "evidence": "TCGA robustness table and degradation figure completed",
            "recommended_wording": "Performance degraded as key modalities were removed, with RNA-containing settings remaining strongest.",
        },
        {
            "claim": "The proposed full model is clearly superior to concat fusion",
            "status": "Do not claim",
            "evidence": f"Concat fusion mean delta vs full = {concat_delta_text}",
            "recommended_wording": "Report concat fusion as a strong baseline; avoid superiority language unless new evidence supports it.",
        },
        {
            "claim": "CPTAC provides external validation",
            "status": "Main text with caution",
            "evidence": f"Path+RNA+clinical C-index {_fmt(cptac['c_index'])}; n={int(cptac['n_samples'])}, events={int(cptac['n_events'])}",
            "recommended_wording": "External inference on CPTAC suggested cross-cohort portability, but event count was limited.",
        },
        {
            "claim": "Proteomics improves survival prediction",
            "status": "Supplementary / exploratory only",
            "evidence": "CPTAC zero-shot proteomics did not improve OS C-index",
            "recommended_wording": "Proteomics contribution should be interpreted as exploratory because the TCGA training source lacks proteomics.",
        },
        {
            "claim": "SurGen is a completed third external validation",
            "status": "Supplementary / caution",
            "evidence": "247 rescued WSI cases; 119 with 5-year survival labels; partial archive corruption limits coverage",
            "recommended_wording": "Report SurGen as a partial external WSI-only validation with explicit archive-recovery caveats.",
        },
    ]
    table = pd.DataFrame(rows)
    table.to_csv(tables_dir / "table_results_readiness_assessment.csv", index=False)

    markdown = ["# Results Readiness Assessment", ""]
    for row in rows:
        markdown.append(f"## {row['claim']}")
        markdown.append(f"- Status: {row['status']}")
        markdown.append(f"- Evidence: {row['evidence']}")
        markdown.append(f"- Recommended wording: {row['recommended_wording']}")
        markdown.append("")
    (tables_dir / "results_readiness_assessment.md").write_text("\n".join(markdown), encoding="utf-8")
    return table


def main() -> None:
    config = OmegaConf.load(PROJECT_ROOT / "configs" / "default.yaml")
    processed_dir = PROJECT_ROOT / str(config.data.processed_dir)
    checkpoint_dir = PROJECT_ROOT / "outputs"
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    tables_dir = PROJECT_ROOT / "manuscript" / "tables"
    figures_dir = PROJECT_ROOT / "manuscript" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    table_1 = _build_table_1(processed_dir, tables_dir)
    cptac_ci = _build_cptac_bootstrap_ci(config, processed_dir, checkpoint_dir, results_dir, tables_dir)
    surgen_ci = _build_surgen_bootstrap_ci(config, processed_dir, checkpoint_dir, results_dir, tables_dir)
    tcga_ci = _build_tcga_bootstrap_ci(config, results_dir, tables_dir)
    table_2 = _build_table_2_with_ci(results_dir, tables_dir, tcga_ci, cptac_ci, surgen_ci)
    missing = _build_missing_modality_figure(results_dir, figures_dir, tables_dir)
    readiness = _build_readiness_assessment(results_dir, tables_dir)

    summary = {
        "table_1_rows": len(table_1),
        "table_2_rows": len(table_2),
        "tcga_ci_rows": len(tcga_ci),
        "cptac_ci_rows": len(cptac_ci),
        "missing_modality_rows": len(missing),
        "readiness_rows": len(readiness),
        "outputs": [
            "manuscript/tables/table_1_cohort_modality_availability.csv",
            "manuscript/tables/table_2_main_results.csv",
            "manuscript/tables/table_tcga_bootstrap_ci.csv",
            "manuscript/tables/table_cptac_external_validation_ci.csv",
            "manuscript/tables/table_surgen_external_validation_ci.csv",
            "manuscript/tables/table_missing_modality_degradation.csv",
            "manuscript/tables/table_results_readiness_assessment.csv",
            "manuscript/tables/results_readiness_assessment.md",
            "manuscript/figures/figure_3_missing_modality_degradation.png",
        ],
    }
    (results_dir / "manuscript_evidence_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

