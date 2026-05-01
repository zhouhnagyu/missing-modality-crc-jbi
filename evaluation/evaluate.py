import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
try:
    from omegaconf import DictConfig
except Exception:  # pragma: no cover - optional at runtime for type hints only
    from typing import Any as DictConfig
from torch.utils.data import DataLoader

from datasets.base_dataset import MultimodalCRCDataset
from models.mmrf import MMRF
from .metrics import calibration_curve, classification_metrics, concordance_index, log_rank_test, time_dependent_auc

logger = logging.getLogger(__name__)


def _move_to_device(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _unpack_batch(batch: tuple) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor], list[str], torch.Tensor | None]:
    if len(batch) == 5:
        features, mask, labels, sample_ids, padding_mask = batch
        return features, mask, labels, sample_ids, padding_mask
    features, mask, labels, sample_ids = batch
    padding_mask = None
    if isinstance(features, dict):
        padding_mask = features.pop("path_padding_mask", None)
    return features, mask, labels, sample_ids, padding_mask


def _resolve_mask(real_mask: torch.Tensor, scenario: dict | None) -> torch.Tensor:
    if scenario is None:
        return real_mask

    if scenario.get("mask") == "random":
        drop_rate = float(scenario.get("drop_rate", 0.0))
        sampled = (torch.rand_like(real_mask) > drop_rate).float()
        effective = (real_mask * sampled).float()
    else:
        scenario_mask = torch.tensor(
            scenario["mask"],
            dtype=torch.float32,
            device=real_mask.device,
        ).unsqueeze(0)
        effective = (real_mask * scenario_mask).float()

    empty_rows = effective.sum(dim=1) == 0
    if empty_rows.any():
        empty_policy = str(scenario.get("empty_policy", "restore_full")) if scenario else "restore_full"
        if empty_policy == "keep_one":
            empty_indices = torch.nonzero(empty_rows, as_tuple=False).flatten()
            for row_idx in empty_indices.tolist():
                available = torch.nonzero(real_mask[row_idx] > 0, as_tuple=False).flatten()
                if available.numel() == 0:
                    continue
                chosen = available[torch.randint(available.numel(), (1,), device=available.device)]
                effective[row_idx, chosen] = 1.0
        else:
            effective[empty_rows] = real_mask[empty_rows]
    return effective


def _task_names(model: MMRF) -> list[str]:
    return list(getattr(model, "classification_tasks", {}).keys())


def _run_inference(
    model: MMRF,
    dataset: MultimodalCRCDataset,
    scenario: dict | None,
    device: torch.device,
) -> dict[str, Any]:
    batch_size = 8 if getattr(dataset, "cohort", "") == "surgen" else 32
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=dataset.collate_fn,
    )
    task_names = _task_names(model)
    outputs: dict[str, list[torch.Tensor]] = {
        "hazard": [],
        "os_time": [],
        "os_event": [],
        "survival_5y": [],
    }
    for task_name in task_names:
        outputs[f"{task_name}_logits"] = []
        outputs[f"{task_name}_targets"] = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            features, real_mask, labels, _sample_ids, padding_mask = _unpack_batch(batch)
            features = _move_to_device(features, device)
            real_mask = real_mask.to(device).float()
            labels = _move_to_device(labels, device)
            effective_mask = _resolve_mask(real_mask, scenario)
            if padding_mask is not None:
                padding_mask = padding_mask.to(device)

            output = model(
                features,
                effective_mask,
                padding_mask=padding_mask,
                available_mask=real_mask,
            )
            outputs["hazard"].append(output["hazard"].detach().cpu())
            if "os_time" in labels:
                outputs["os_time"].append(labels["os_time"].detach().cpu())
            if "os_event" in labels:
                outputs["os_event"].append(labels["os_event"].detach().cpu())
            if "survival_5y" in labels:
                outputs["survival_5y"].append(labels["survival_5y"].detach().cpu().reshape(-1))
            for task_name in task_names:
                outputs[f"{task_name}_logits"].append(output["task_logits"][task_name].detach().cpu())
                task_target = labels.get(task_name)
                if task_target is None:
                    task_target = torch.full(
                        (output["task_logits"][task_name].shape[0],),
                        -1,
                        dtype=torch.long,
                    )
                else:
                    task_target = task_target.detach().cpu().reshape(-1)
                outputs[f"{task_name}_targets"].append(task_target)

    aggregated: dict[str, Any] = {
        "hazard": torch.cat(outputs["hazard"], dim=0) if outputs["hazard"] else torch.empty(0),
    }
    if outputs["os_time"] and outputs["os_event"]:
        aggregated["os_time"] = torch.cat(outputs["os_time"], dim=0)
        aggregated["os_event"] = torch.cat(outputs["os_event"], dim=0)
    if outputs["survival_5y"]:
        aggregated["survival_5y"] = torch.cat(outputs["survival_5y"], dim=0)
    for task_name in task_names:
        aggregated[f"{task_name}_logits"] = torch.cat(outputs[f"{task_name}_logits"], dim=0)
        aggregated[f"{task_name}_targets"] = torch.cat(outputs[f"{task_name}_targets"], dim=0)
    return aggregated


def evaluate_model(
    model: MMRF,
    dataset: MultimodalCRCDataset,
    scenario: dict | None,
    config: DictConfig,
    device: str = "cuda",
) -> dict[str, float]:
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model.to(torch_device)
    outputs = _run_inference(model, dataset, scenario, torch_device)

    metrics: dict[str, float] = {}
    if "os_time" in outputs and "os_event" in outputs and outputs["os_time"].numel():
        aucs = time_dependent_auc(
            outputs["hazard"],
            outputs["os_time"],
            outputs["os_event"],
            [float(t) for t in config.evaluation.eval_time_points],
        )
        risk_scores = torch.sigmoid(outputs["hazard"]).sum(dim=1)
        metrics.update({
            "c_index": concordance_index(outputs["hazard"], outputs["os_time"], outputs["os_event"]),
            "auc_1yr": float(aucs.get(1.0, float("nan"))),
            "auc_3yr": float(aucs.get(3.0, float("nan"))),
            "auc_5yr": float(aucs.get(5.0, float("nan"))),
            "logrank_p": log_rank_test(risk_scores, outputs["os_time"], outputs["os_event"]),
        })
    else:
        metrics.update({
            "c_index": float("nan"),
            "auc_1yr": float("nan"),
            "auc_3yr": float("nan"),
            "auc_5yr": float("nan"),
            "logrank_p": float("nan"),
        })

    if "survival_5y" in outputs and outputs["survival_5y"].numel():
        risk_scores = torch.sigmoid(outputs["hazard"]).sum(dim=1)
        survival_logits = torch.stack([-risk_scores, risk_scores], dim=1)
        survival_metrics = classification_metrics(survival_logits, outputs["survival_5y"].reshape(-1))
        metrics["survival_5y_accuracy"] = float(survival_metrics["accuracy"])
        metrics["survival_5y_auroc"] = float(survival_metrics["auroc"])
        metrics["survival_5y_auprc"] = float(survival_metrics["auprc"])
        metrics["survival_5y_f1_macro"] = float(survival_metrics["f1_macro"])
    else:
        metrics["survival_5y_accuracy"] = float("nan")
        metrics["survival_5y_auroc"] = float("nan")
        metrics["survival_5y_auprc"] = float("nan")
        metrics["survival_5y_f1_macro"] = float("nan")

    for task_name in _task_names(model):
        task_metrics = classification_metrics(
            outputs[f"{task_name}_logits"],
            outputs[f"{task_name}_targets"],
        )
        metrics[f"{task_name}_accuracy"] = float(task_metrics["accuracy"])
        metrics[f"{task_name}_auroc"] = float(task_metrics["auroc"])
        metrics[f"{task_name}_auprc"] = float(task_metrics["auprc"])
        metrics[f"{task_name}_f1_macro"] = float(task_metrics["f1_macro"])
    return metrics


def evaluate_robustness(
    model: MMRF,
    dataset: MultimodalCRCDataset,
    config: DictConfig,
    scenarios: list[dict],
    device: str = "cuda",
    save_path: Path | None = None,
) -> pd.DataFrame:
    records = []
    for scenario in scenarios:
        metrics = evaluate_model(model, dataset, scenario, config, device=device)
        metrics["scenario"] = scenario["name"]
        records.append(metrics)
    results = pd.DataFrame.from_records(records).set_index("scenario")
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(save_path)
    return results


def evaluate_ensemble(
    models: list[MMRF],
    dataset: MultimodalCRCDataset,
    config: DictConfig,
    scenario: dict | None = None,
    device: str = "cuda",
) -> dict[str, float]:
    if not models:
        raise ValueError("At least one model is required for ensembling.")

    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    task_names = _task_names(models[0])
    ensemble_outputs = []
    for model in models:
        model.to(torch_device)
        ensemble_outputs.append(_run_inference(model, dataset, scenario, torch_device))

    hazards = torch.stack([output["hazard"] for output in ensemble_outputs], dim=0).mean(dim=0)
    metrics: dict[str, float] = {}
    reference = ensemble_outputs[0]
    if "os_time" in reference and "os_event" in reference and reference["os_time"].numel():
        aucs = time_dependent_auc(
            hazards,
            reference["os_time"],
            reference["os_event"],
            [float(t) for t in config.evaluation.eval_time_points],
        )
        metrics.update({
            "c_index": concordance_index(hazards, reference["os_time"], reference["os_event"]),
            "auc_1yr": float(aucs.get(1.0, float("nan"))),
            "auc_3yr": float(aucs.get(3.0, float("nan"))),
            "auc_5yr": float(aucs.get(5.0, float("nan"))),
        })
    else:
        metrics.update({
            "c_index": float("nan"),
            "auc_1yr": float("nan"),
            "auc_3yr": float("nan"),
            "auc_5yr": float("nan"),
        })

    if "survival_5y" in reference and reference["survival_5y"].numel():
        risk_scores = torch.sigmoid(hazards).sum(dim=1)
        survival_logits = torch.stack([-risk_scores, risk_scores], dim=1)
        survival_metrics = classification_metrics(survival_logits, reference["survival_5y"].reshape(-1))
        metrics["survival_5y_accuracy"] = float(survival_metrics["accuracy"])
        metrics["survival_5y_auroc"] = float(survival_metrics["auroc"])
        metrics["survival_5y_auprc"] = float(survival_metrics["auprc"])
        metrics["survival_5y_f1_macro"] = float(survival_metrics["f1_macro"])
    else:
        metrics["survival_5y_accuracy"] = float("nan")
        metrics["survival_5y_auroc"] = float("nan")
        metrics["survival_5y_auprc"] = float("nan")
        metrics["survival_5y_f1_macro"] = float("nan")

    for task_name in task_names:
        logits = torch.stack(
            [output[f"{task_name}_logits"] for output in ensemble_outputs],
            dim=0,
        ).mean(dim=0)
        task_metrics = classification_metrics(logits, reference[f"{task_name}_targets"])
        metrics[f"{task_name}_accuracy"] = float(task_metrics["accuracy"])
        metrics[f"{task_name}_auroc"] = float(task_metrics["auroc"])
        metrics[f"{task_name}_auprc"] = float(task_metrics["auprc"])
        metrics[f"{task_name}_f1_macro"] = float(task_metrics["f1_macro"])
    return metrics


def calibration_table(
    model: MMRF,
    dataset: MultimodalCRCDataset,
    scenario: dict | None,
    time_point: float,
    device: str = "cuda",
) -> pd.DataFrame:
    torch_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model.to(torch_device)
    outputs = _run_inference(model, dataset, scenario, torch_device)
    if "os_time" not in outputs or "os_event" not in outputs:
        return pd.DataFrame(columns=["predicted", "observed"])
    predicted_survival = 1.0 - torch.sigmoid(outputs["hazard"]).mean(dim=1).detach().cpu().numpy()
    predicted, observed = calibration_curve(
        predicted_survival,
        outputs["os_time"].detach().cpu().numpy(),
        outputs["os_event"].detach().cpu().numpy(),
        time_point=time_point,
    )
    return pd.DataFrame({"predicted": predicted, "observed": observed})

