import torch
import torch.nn as nn


class SurvivalHead(nn.Module):
    """Discrete-time hazard prediction head.

    Input:  (B, input_dim)
    Output: (B, num_time_bins) hazard logits
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 128,
                 num_time_bins: int = 4, dropout: float = 0.3) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_time_bins),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.network(h)


class ClassificationHead(nn.Module):
    """Multi-task classification head for mutation and biomarker prediction.

    Input:  (B, input_dim)
    Output: dict mapping task name -> logits tensor
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 64,
                 tasks: dict[str, int] | None = None,
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.tasks = tasks or {"kras": 2, "braf": 2, "nras": 2}
        self.heads = nn.ModuleDict({
            task_name: nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
            for task_name, num_classes in self.tasks.items()
        })

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        return {task_name: head(h) for task_name, head in self.heads.items()}

