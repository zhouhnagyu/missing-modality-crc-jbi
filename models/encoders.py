import torch
import torch.nn as nn

from .attention_mil import GatedAttentionPool


def _lecun_init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        std = (1.0 / module.in_features) ** 0.5
        nn.init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class _SNNEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], embed_dim: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.SELU(),
                nn.AlphaDropout(dropout),
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, embed_dim))
        self.network = nn.Sequential(*layers)
        self.network.apply(_lecun_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PathEncoder(nn.Module):
    """Attention MIL encoder for WSI patch features 鈫?slide embedding.

    Input:  (B, N_patches, input_dim) with optional padding_mask (B, N_patches)
    Output: (B, embed_dim)
    """

    def __init__(self, input_dim: int = 1024, hidden_dim: int = 512,
                 attention_dim: int = 256, embed_dim: int = 256,
                 pooling: str = "gated_attention") -> None:
        super().__init__()
        self.pooling = pooling
        self.patch_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.attention_pool = GatedAttentionPool(input_dim=hidden_dim, hidden_dim=attention_dim)
        output_input_dim = hidden_dim * 2 if pooling == "hybrid_attention_mean" else hidden_dim
        self.output_projection = nn.Linear(output_input_dim, embed_dim)
        self.last_attention_weights: torch.Tensor | None = None
        self.last_mean_pool: torch.Tensor | None = None

    def forward(self, x: torch.Tensor,
                padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        patch_embeddings = self.patch_projection(x)
        pooled, attention_weights = self.attention_pool(patch_embeddings, padding_mask=padding_mask)
        self.last_attention_weights = attention_weights
        if self.pooling == "hybrid_attention_mean":
            if padding_mask is None:
                mean_pool = patch_embeddings.mean(dim=1)
            else:
                valid_mask = (~padding_mask.bool()).unsqueeze(-1).to(patch_embeddings.dtype)
                denom = valid_mask.sum(dim=1).clamp_min(1.0)
                mean_pool = (patch_embeddings * valid_mask).sum(dim=1) / denom
            self.last_mean_pool = mean_pool
            pooled = torch.cat([pooled, mean_pool], dim=-1)
        else:
            self.last_mean_pool = None
        return self.output_projection(pooled)


class RNAEncoder(nn.Module):
    """Self-Normalizing Network for gene expression.

    Input:  (B, n_genes)
    Output: (B, embed_dim)
    """

    def __init__(self, input_dim: int = 2000, hidden_dims: list[int] | None = None,
                 embed_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.network = _SNNEncoder(
            input_dim=input_dim,
            hidden_dims=hidden_dims or [512, 256],
            embed_dim=embed_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ProtEncoder(nn.Module):
    """Self-Normalizing Network for protein abundance.

    Input:  (B, n_proteins)
    Output: (B, embed_dim)
    """

    def __init__(self, input_dim: int = 1000, hidden_dims: list[int] | None = None,
                 embed_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.network = _SNNEncoder(
            input_dim=input_dim,
            hidden_dims=hidden_dims or [512, 256],
            embed_dim=embed_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ClinEncoder(nn.Module):
    """MLP encoder for clinical features.

    Input:  (B, n_clin_features)
    Output: (B, embed_dim)
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128,
                 embed_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

