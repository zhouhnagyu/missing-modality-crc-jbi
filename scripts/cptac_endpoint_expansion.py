"""Evaluate exploratory CPTAC endpoints from raw clinical follow-up fields.

This script is intentionally inference-only. It reuses trained TCGA ensemble
checkpoints and evaluates whether model scores transfer to CPTAC endpoints
with more events than OS, especially tumor status and new tumor event.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cptac_dataset import CPTACDataset
from evaluation.evaluate import _resolve_mask, _task_names, _unpack_batch
from scripts.evaluate import SCENARIO_REGISTRY, _load_models, _subset_for_scenario


RAW_CLINICAL_DIR = Path("/path/to/public_crc_datasets/cptac/omics_raw_package/colon_v0.0.1")
ENDPOINTS = [
    "vital_dead_event",
    "tumor_present_event",
    "new_tumor_event_binary",
    "disease_activity_event",
    "os_event",
    "kras",
    "braf",
    "nras",
]


def _move_to_device(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _norm_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def _first_non_empty(series: pd.Series) -> object:
    for value in series:
        if pd.notna(value) and str(value).strip() not in {"", "nan", "NaN"}:
            return value
    return np.nan


def _any_yes(series: pd.Series) -> float:
    values = series.dropna().astype(str).str.strip().str.lower()
    if values.empty:
        return np.nan
    if values.isin(["yes", "y", "true", "1"]).any():
        return 1.0
    if values.isin(["no", "n", "false", "0"]).any():
        return 0.0
    return np.nan


def _build_endpoint_table(processed_dir: Path, raw_clinical_dir: Path) -> pd.DataFrame:
    labels = torch.load(processed_dir / "labels.pt", map_location="cpu", weights_only=False)

    processed = pd.DataFrame({"sample_id": [str(value).upper() for value in labels["sample_ids"]]})
    for key, values in labels.items():
        if key == "sample_ids":
            continue
        processed[key] = [value.item() if hasattr(value, "item") else value for value in values]

    xls_path = raw_clinical_dir / "Colon_One_Year_Clinical_Data_20160927.xls"
    tsi_path = raw_clinical_dir / "clinical.tsi.gz"
    xls = pd.read_excel(xls_path, sheet_name="Sheet1", engine="xlrd")
    xls["sample_id"] = xls["PPID"].astype(str).str.strip().str.upper()
    xls = xls[xls["sample_id"].notna() & (xls["sample_id"] != "NAN")]

    columns = {
        "vital_status": "Vital Status (at time of last contact)",
        "date_last_contact": "Date of Last Contact (Do not answer if patient is deceased)",
        "date_death": "Date of Death",
        "tumor_status": "Tumor Status (at time of last contact or death)",
        "new_tumor_event": "New Tumor Event After Initial Treatment",
        "new_tumor_type": "Type of New Tumor Event",
        "new_tumor_site": "Anatomic Site of New Tumor Event",
        "date_new_tumor_event": "Date of New Tumor Event After Initial Treatment",
        "method_new_event": "Method Of Diagnosis of New Tumor Event",
    }
    for column in columns.values():
        if column not in xls.columns:
            xls[column] = np.nan

    patient = xls.groupby("sample_id").agg(
        vital_status=(columns["vital_status"], _first_non_empty),
        date_last_contact=(columns["date_last_contact"], _first_non_empty),
        date_death=(columns["date_death"], _first_non_empty),
        tumor_status=(columns["tumor_status"], _first_non_empty),
        new_tumor_event=(columns["new_tumor_event"], _any_yes),
        new_tumor_type=(columns["new_tumor_type"], _first_non_empty),
        new_tumor_site=(columns["new_tumor_site"], _first_non_empty),
        date_new_tumor_event=(columns["date_new_tumor_event"], _first_non_empty),
        method_new_event=(columns["method_new_event"], _first_non_empty),
    ).reset_index()

    if tsi_path.exists():
        tsi = pd.read_csv(tsi_path, sep="\t", compression="gzip", low_memory=False)
        tsi_patient = tsi.set_index("attrib_name").transpose().reset_index().rename(columns={"index": "sample_id"})
        tsi_patient["sample_id"] = tsi_patient["sample_id"].astype(str).str.upper()
        keep = ["sample_id"] + [
            column
            for column in ["Vital.Status", "Tumor.Status", "Synchronous_Tumors"]
            if column in tsi_patient.columns
        ]
        patient = patient.merge(tsi_patient[keep], on="sample_id", how="outer")
        if "Vital.Status" in patient:
            patient["vital_status"] = patient["vital_status"].combine_first(patient["Vital.Status"])
        if "Tumor.Status" in patient:
            patient["tumor_status"] = patient["tumor_status"].combine_first(patient["Tumor.Status"])

    patient["vital_dead_event"] = patient["vital_status"].map(
        lambda value: 1.0 if _norm_text(value) in {"deceased", "dead"} else (
            0.0 if _norm_text(value) in {"living", "alive"} else np.nan
        )
    )
    patient["tumor_present_event"] = patient["tumor_status"].map(
        lambda value: 1.0 if "with" in _norm_text(value) and "tumor" in _norm_text(value) else (
            0.0 if "tumor free" in _norm_text(value) or _norm_text(value) == "free" else np.nan
        )
    )
    patient["new_tumor_event_binary"] = patient["new_tumor_event"]
    patient["disease_activity_event"] = np.nan
    for idx, row in patient.iterrows():
        values = [row.get("tumor_present_event"), row.get("new_tumor_event_binary")]
        values = [value for value in values if pd.notna(value)]
        if values:
            patient.loc[idx, "disease_activity_event"] = float(any(float(value) == 1.0 for value in values))

    return patient.merge(processed, on="sample_id", how="outer", suffixes=("", "_processed"))


def _predict_ensemble(models, dataset: CPTACDataset, scenario: dict, config, device: str) -> pd.DataFrame:
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    task_names = _task_names(models[0])
    rows: list[pd.DataFrame] = []

    for model_idx, model in enumerate(models):
        model.to(torch_device)
        model.eval()
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)
        model_rows: list[dict[str, float | str | int]] = []
        with torch.no_grad():
            for batch in loader:
                features, real_mask, _labels, sample_ids, padding_mask = _unpack_batch(batch)
                features = _move_to_device(features, torch_device)
                real_mask = real_mask.to(torch_device).float()
                effective_mask = _resolve_mask(real_mask, scenario)
                if padding_mask is not None:
                    padding_mask = padding_mask.to(torch_device)
                output = model(
                    features,
                    effective_mask,
                    padding_mask=padding_mask,
                    available_mask=real_mask,
                )
                risk = torch.sigmoid(output["hazard"]).sum(dim=1).detach().cpu().numpy()
                task_probs = {
                    task_name: torch.softmax(output["task_logits"][task_name], dim=1)[:, 1].detach().cpu().numpy()
                    for task_name in task_names
                }
                for row_idx, sample_id in enumerate(sample_ids):
                    row: dict[str, float | str | int] = {
                        "sample_id": str(sample_id).upper(),
                        "model_idx": model_idx,
                        "risk_score": float(risk[row_idx]),
                    }
                    for task_name, probs in task_probs.items():
                        row[f"{task_name}_prob"] = float(probs[row_idx])
                    model_rows.append(row)
        rows.append(pd.DataFrame(model_rows))

    stacked = pd.concat(rows, ignore_index=True)
    aggregate_cols = [column for column in stacked.columns if column.endswith("_prob") or column == "risk_score"]
    return stacked.groupby("sample_id", as_index=False)[aggregate_cols].mean()


def _bootstrap_auc(y_true: np.ndarray, y_score: np.ndarray, metric: str, n_bootstrap: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    values = []
    indices = np.arange(len(y_true))
    for _ in range(n_bootstrap):
        sample = rng.choice(indices, size=len(indices), replace=True)
        if len(np.unique(y_true[sample])) < 2:
            continue
        if metric == "auroc":
            values.append(roc_auc_score(y_true[sample], y_score[sample]))
        else:
            values.append(average_precision_score(y_true[sample], y_score[sample]))
    if not values:
        return np.nan, np.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def _score_endpoints(predictions: pd.DataFrame, endpoints: pd.DataFrame, scenario_name: str) -> pd.DataFrame:
    merged = predictions.merge(endpoints, on="sample_id", how="left")
    rows: list[dict[str, float | str | int]] = []
    for endpoint in ENDPOINTS:
        if endpoint not in merged.columns:
            continue
        score_col = f"{endpoint}_prob" if f"{endpoint}_prob" in merged.columns else "risk_score"
        if endpoint in {"kras", "braf", "nras"}:
            score_col = f"{endpoint}_prob"
        if score_col not in merged.columns:
            continue
        y = pd.to_numeric(merged[endpoint], errors="coerce")
        score = pd.to_numeric(merged[score_col], errors="coerce")
        valid = y.notna() & score.notna() & ~y.isin([-1, -999])
        y_valid = y[valid].astype(int).to_numpy()
        score_valid = score[valid].astype(float).to_numpy()
        if len(y_valid) == 0 or len(np.unique(y_valid)) < 2:
            auroc = np.nan
            auprc = np.nan
            auroc_low = auroc_high = auprc_low = auprc_high = np.nan
        else:
            auroc = float(roc_auc_score(y_valid, score_valid))
            auprc = float(average_precision_score(y_valid, score_valid))
            auroc_low, auroc_high = _bootstrap_auc(y_valid, score_valid, "auroc")
            auprc_low, auprc_high = _bootstrap_auc(y_valid, score_valid, "auprc")
        rows.append({
            "scenario": scenario_name,
            "endpoint": endpoint,
            "score": score_col,
            "n": int(len(y_valid)),
            "n_positive": int((y_valid == 1).sum()) if len(y_valid) else 0,
            "n_negative": int((y_valid == 0).sum()) if len(y_valid) else 0,
            "auroc": auroc,
            "auroc_ci95": f"{auroc_low:.3f}-{auroc_high:.3f}" if np.isfinite(auroc_low) else "",
            "auprc": auprc,
            "auprc_ci95": f"{auprc_low:.3f}-{auprc_high:.3f}" if np.isfinite(auprc_low) else "",
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint-dir", default="outputs")
    parser.add_argument("--raw-clinical-dir", default=str(RAW_CLINICAL_DIR))
    parser.add_argument("--output-prefix", default="cptac_endpoint_expansion")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    processed_dir = Path(config.data.processed_dir) / "cptac"
    endpoint_table = _build_endpoint_table(processed_dir, Path(args.raw_clinical_dir))
    models = _load_models(config, Path(args.checkpoint_dir))
    if not models:
        raise FileNotFoundError(f"No checkpoints found under {args.checkpoint_dir}")

    results_dir = Path("evaluation/results")
    tables_dir = Path("manuscript/tables")
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    endpoint_table.to_csv(results_dir / f"{args.output_prefix}_patient_table.csv", index=False)
    all_scores = []
    all_predictions = []
    for scenario in SCENARIO_REGISTRY["cptac"]:
        dataset = _subset_for_scenario("cptac", processed_dir, scenario)
        predictions = _predict_ensemble(models, dataset, scenario, config, str(config.device))
        predictions["scenario"] = scenario["name"]
        all_predictions.append(predictions)
        scores = _score_endpoints(predictions, endpoint_table, scenario["name"])
        all_scores.append(scores)
        print(f"{scenario['name']}: n={len(predictions)}")

    pred_df = pd.concat(all_predictions, ignore_index=True)
    score_df = pd.concat(all_scores, ignore_index=True)
    pred_df.to_csv(results_dir / f"{args.output_prefix}_predictions.csv", index=False)
    score_df.to_csv(results_dir / f"{args.output_prefix}_metrics.csv", index=False)
    score_df.to_csv(tables_dir / f"table_{args.output_prefix}_metrics.csv", index=False)
    print(score_df.to_string(index=False))


if __name__ == "__main__":
    main()

