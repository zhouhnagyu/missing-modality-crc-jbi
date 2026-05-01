from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd
import torch
import torch.nn as nn

from datasets.base_dataset import MultimodalCRCDataset
from evaluation.evaluate import evaluate_model


@dataclass
class BaselineSpec:
    name: str
    builder: Callable[[], nn.Module]
    mask: list[int] | None = None


class _SingleTaskMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EarlyConcatBaseline(nn.Module):
    """Simple baseline with zero-filled feature concatenation."""

    def __init__(
        self,
        input_dims: dict[str, int],
        num_time_bins: int = 4,
        tasks: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        total_dim = sum(input_dims.values())
        self.input_dims = input_dims
        self.classification_tasks = tasks or {}
        self.backbone = nn.Sequential(
            nn.Linear(total_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.hazard_head = _SingleTaskMLP(256, num_time_bins)
        self.task_heads = nn.ModuleDict({
            task_name: _SingleTaskMLP(256, num_classes)
            for task_name, num_classes in self.classification_tasks.items()
        })

    def forward(self, features: dict[str, torch.Tensor], mask: torch.Tensor,
                padding_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        del padding_mask
        batch_size = mask.size(0)
        concat_features = []
        for modality, dim in self.input_dims.items():
            tensor = features.get(modality)
            if tensor is None:
                tensor = torch.zeros(batch_size, dim, device=mask.device)
            elif modality == "path":
                tensor = tensor.mean(dim=1)
            concat_features.append(tensor)
        fused = self.backbone(torch.cat(concat_features, dim=1))
        outputs = {
            "hazard": self.hazard_head(fused),
            "h_fused": fused,
        }
        task_logits = {task_name: head(fused) for task_name, head in self.task_heads.items()}
        if task_logits:
            outputs["task_logits"] = task_logits
            for task_name, logits in task_logits.items():
                outputs[f"{task_name}_logits"] = logits
        return outputs


def compare_baselines(dataset: MultimodalCRCDataset, config, baselines: list[BaselineSpec],
                      device: str = "cuda") -> pd.DataFrame:
    """Evaluate a list of baseline specs using the shared evaluation protocol."""
    records = []
    for baseline in baselines:
        model = baseline.builder()
        metrics = evaluate_model(model, dataset, baseline.mask, config, device=device)
        metrics["method"] = baseline.name
        records.append(metrics)
    return pd.DataFrame.from_records(records).set_index("method")

