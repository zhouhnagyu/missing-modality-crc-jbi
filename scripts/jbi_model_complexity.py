"""Measure model parameter counts and inference latency for JBI revision.

Outputs:
    evaluation/results/jbi_model_parameter_counts.csv
    evaluation/results/jbi_inference_time.csv
    manuscript/tables/table_jbi_model_complexity.csv
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.tcga_dataset import TCGADataset
from models.mmrf import MMRF
from scripts.train import _eligible_training_ids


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


def _count_parameters(model: MMRF) -> pd.DataFrame:
    modules = {
        "PathEncoder": model.encoders["path"],
        "RNAEncoder": model.encoders["rna"],
        "ProtEncoder": model.encoders["prot"],
        "ClinEncoder": model.encoders["clin"],
        "PromptGenerator": model.prompt_generator,
        "Fusion": model.fusion,
        "SurvivalHead": model.survival_head,
        "ClassificationHead": model.classification_head,
    }
    rows = []
    seen = set()
    for name, module in modules.items():
        params = list(module.parameters())
        total = sum(p.numel() for p in params)
        trainable = sum(p.numel() for p in params if p.requires_grad)
        seen.update(id(p) for p in params)
        rows.append({
            "component": name,
            "parameters": int(total),
            "trainable_parameters": int(trainable),
            "parameters_million": total / 1_000_000,
        })
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rows.append({
        "component": "Total",
        "parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "parameters_million": total_params / 1_000_000,
    })
    return pd.DataFrame(rows)


def _load_model(config, checkpoint_path: Path | None) -> MMRF:
    model = MMRF(config)
    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _batch_for_benchmark(config, batch_size: int) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]:
    processed_root = Path(config.data.processed_dir)
    dataset = TCGADataset(processed_root / "tcga")
    eligible = _eligible_training_ids(dataset, "tcga")[: max(batch_size, 1)]
    if len(eligible) < batch_size:
        eligible = eligible * ((batch_size // max(len(eligible), 1)) + 1)
        eligible = eligible[:batch_size]
    bench_dataset = TCGADataset(processed_root / "tcga", sample_ids=eligible)
    loader = DataLoader(
        bench_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=bench_dataset.collate_fn,
    )
    features, real_mask, _labels, _sample_ids, padding_mask = _unpack_batch(next(iter(loader)))
    # TCGA primary setting uses path + RNA + clinical; proteomics is absent.
    scenario = torch.tensor([1.0, 1.0, 0.0, 1.0]).unsqueeze(0)
    mask = real_mask.float() * scenario
    empty = mask.sum(dim=1) == 0
    if empty.any():
        mask[empty] = real_mask[empty].float()
    return features, mask.float(), padding_mask


def _benchmark_device(
    model: MMRF,
    features: dict[str, torch.Tensor],
    mask: torch.Tensor,
    padding_mask: torch.Tensor | None,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> dict[str, float | str | int]:
    model = model.to(device)
    model.eval()
    dev_features = _move_to_device(features, device)
    dev_mask = mask.to(device)
    dev_padding = padding_mask.to(device) if padding_mask is not None else None

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dev_features, dev_mask, padding_mask=dev_padding, available_mask=mask.to(device))
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        elapsed_ms = []
        for _ in range(repeats):
            start = time.perf_counter()
            _ = model(dev_features, dev_mask, padding_mask=dev_padding, available_mask=mask.to(device))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_ms.append((time.perf_counter() - start) * 1000.0)

    batch_size = int(mask.shape[0])
    return {
        "device": str(device),
        "batch_size": batch_size,
        "repeats": repeats,
        "mean_batch_ms": statistics.mean(elapsed_ms),
        "std_batch_ms": statistics.stdev(elapsed_ms) if len(elapsed_ms) > 1 else 0.0,
        "median_batch_ms": statistics.median(elapsed_ms),
        "mean_sample_ms": statistics.mean(elapsed_ms) / batch_size,
        "median_sample_ms": statistics.median(elapsed_ms) / batch_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="outputs/ablation/full_model/fold_0/config.yaml")
    parser.add_argument("--checkpoint", default="outputs/ablation/full_model/fold_0/best_model.pt")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    model = _load_model(config, Path(args.checkpoint))
    params = _count_parameters(model)

    features, mask, padding_mask = _batch_for_benchmark(config, args.batch_size)
    latency_rows = []
    latency_rows.append(_benchmark_device(model, features, mask, padding_mask, torch.device("cpu"), args.warmup, args.repeats))
    if torch.cuda.is_available():
        latency_rows.append(_benchmark_device(model, features, mask, padding_mask, torch.device("cuda"), args.warmup, args.repeats))

    latency = pd.DataFrame(latency_rows)
    results_dir = Path("evaluation/results")
    tables_dir = Path("manuscript/tables")
    results_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    params.to_csv(results_dir / "jbi_model_parameter_counts.csv", index=False)
    latency.to_csv(results_dir / "jbi_inference_time.csv", index=False)

    total = params[params["component"] == "Total"].iloc[0]
    table = params.copy()
    table["parameters_million"] = table["parameters_million"].map(lambda value: f"{value:.3f}")
    latency_summary = "; ".join(
        f"{row.device}: {row.mean_sample_ms:.3f} ms/sample"
        for row in latency.itertuples(index=False)
    )
    table["inference_latency"] = ""
    table.loc[table["component"] == "Total", "inference_latency"] = latency_summary
    table.loc[table["component"] == "Total", "notes"] = (
        f"Total trainable parameters={int(total.trainable_parameters):,}; "
        f"benchmark batch size={args.batch_size}; {json.dumps({'warmup': args.warmup, 'repeats': args.repeats})}"
    )
    table.to_csv(tables_dir / "table_jbi_model_complexity.csv", index=False)

    print(params.to_string(index=False))
    print(latency.to_string(index=False))


if __name__ == "__main__":
    main()

