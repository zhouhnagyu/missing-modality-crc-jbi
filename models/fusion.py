import torch
import torch.nn as nn


class ModalityAwareFusion(nn.Module):
    """Cross-attention fusion with modality type and availability encoding.

    Uses learnable query tokens that attend to all modality embeddings
    via multi-head cross-attention.

    Args:
        embed_dim: Dimension of embeddings
        num_heads: Number of attention heads
        num_queries: Number of learnable query tokens
        num_modalities: Number of modalities
        use_type_embedding: Add modality type embeddings
        use_availability_embedding: Add real-vs-prompted marker
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 4,
                 num_queries: int = 4, num_modalities: int = 4,
                 use_type_embedding: bool = True,
                 use_availability_embedding: bool = True) -> None:
        super().__init__()
        self.last_attention_weights: torch.Tensor | None = None
        self.num_modalities = num_modalities
        self.use_type_embedding = use_type_embedding
        self.use_availability_embedding = use_availability_embedding

        self.query_tokens = nn.Parameter(torch.randn(num_queries, embed_dim))
        self.type_embedding = nn.Embedding(num_modalities, embed_dim) if use_type_embedding else None
        self.availability_embedding = (
            nn.Embedding(2, embed_dim) if use_availability_embedding else None
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, embeddings: dict[str, torch.Tensor],
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: {modality_name: (B, D)} 鈥?all 4 modalities (real + prompted)
            mask: (B, 4) 鈥?1 if real, 0 if prompted

        Returns:
            h_fused: (B, embed_dim) 鈥?fused representation
        Stores self.last_attention_weights for interpretability.
        """
        modality_names = list(embeddings.keys())
        if len(modality_names) != self.num_modalities:
            raise ValueError(
                f"Expected {self.num_modalities} modality embeddings, got {len(modality_names)}"
            )
        if mask.ndim != 2 or mask.shape[1] != self.num_modalities:
            raise ValueError(
                f"mask must have shape (B, {self.num_modalities}), got {tuple(mask.shape)}"
            )

        stacked = torch.stack([embeddings[name] for name in modality_names], dim=1)
        batch_size, _, embed_dim = stacked.shape

        if self.type_embedding is not None:
            type_ids = torch.arange(self.num_modalities, device=stacked.device)
            stacked = stacked + self.type_embedding(type_ids).unsqueeze(0)

        if self.availability_embedding is not None:
            stacked = stacked + self.availability_embedding(mask.to(stacked.device).long())

        queries = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        attn_output, attn_weights = self.cross_attention(
            query=queries,
            key=stacked,
            value=stacked,
            need_weights=True,
            average_attn_weights=True,
        )

        fused_queries = self.norm1(queries + attn_output)
        fused_queries = self.norm2(fused_queries + self.ffn(fused_queries))
        self.last_attention_weights = attn_weights

        return fused_queries.mean(dim=1).reshape(batch_size, embed_dim)


class ConcatFusion(nn.Module):
    """Simple concatenation fusion baseline.

    This baseline concatenates completed modality embeddings plus the binary
    availability mask and projects them back to the shared embedding dimension
    expected by the prediction heads. It intentionally avoids cross-attention
    and query tokens so that the ``concat_fusion`` ablation is a true fusion
    architecture change rather than a config-only no-op.
    """

    def __init__(self, embed_dim: int = 256, num_modalities: int = 4,
                 hidden_dim: int | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        self.last_attention_weights: torch.Tensor | None = None
        self.num_modalities = num_modalities
        hidden_dim = hidden_dim or embed_dim * 2
        self.network = nn.Sequential(
            nn.Linear(embed_dim * num_modalities + num_modalities, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, embeddings: dict[str, torch.Tensor],
                mask: torch.Tensor) -> torch.Tensor:
        modality_names = list(embeddings.keys())
        if len(modality_names) != self.num_modalities:
            raise ValueError(
                f"Expected {self.num_modalities} modality embeddings, got {len(modality_names)}"
            )
        if mask.ndim != 2 or mask.shape[1] != self.num_modalities:
            raise ValueError(
                f"mask must have shape (B, {self.num_modalities}), got {tuple(mask.shape)}"
            )
        concatenated = torch.cat([embeddings[name] for name in modality_names], dim=1)
        concatenated = torch.cat([concatenated, mask.to(concatenated.device, concatenated.dtype)], dim=1)
        self.last_attention_weights = None
        return self.network(concatenated)


class MeanFusion(nn.Module):
    """Mask-aware mean fusion baseline.

    This baseline averages only the embeddings of truly available modalities,
    producing a shared latent representation similar in spirit to shared-space
    incomplete-modality baselines. It intentionally avoids query tokens,
    cross-attention, and prompt-conditioned reconstruction.
    """

    def __init__(self, embed_dim: int = 256, num_modalities: int = 4) -> None:
        super().__init__()
        self.last_attention_weights: torch.Tensor | None = None
        self.num_modalities = num_modalities
        self.output_norm = nn.LayerNorm(embed_dim)

    def forward(self, embeddings: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        modality_names = list(embeddings.keys())
        if len(modality_names) != self.num_modalities:
            raise ValueError(
                f"Expected {self.num_modalities} modality embeddings, got {len(modality_names)}"
            )
        if mask.ndim != 2 or mask.shape[1] != self.num_modalities:
            raise ValueError(
                f"mask must have shape (B, {self.num_modalities}), got {tuple(mask.shape)}"
            )

        stacked = torch.stack([embeddings[name] for name in modality_names], dim=1)
        weights = mask.to(stacked.device, stacked.dtype).unsqueeze(-1)
        weighted = stacked * weights
        denom = weights.sum(dim=1).clamp_min(1.0)
        self.last_attention_weights = None
        return self.output_norm(weighted.sum(dim=1) / denom)


class MCATLikeCoAttentionFusion(nn.Module):
    """Embedding-level co-attention baseline inspired by MCAT-style fusion.

    MCAT performs pathology-omics co-attention under a complete-case assumption.
    This lightweight comparator keeps the same encoders and prediction heads as
    the rest of this repository, but replaces prompt-aware cross-attention with
    a two-stream pathology/RNA co-attention block plus clinical context. It is a
    same-split method-family proxy, not a line-by-line reproduction of MCAT.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_modalities: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.last_attention_weights: torch.Tensor | None = None
        self.num_modalities = num_modalities
        self.path_to_rna = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        self.rna_to_path = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=dropout)
        self.path_norm = nn.LayerNorm(embed_dim)
        self.rna_norm = nn.LayerNorm(embed_dim)
        self.clin_gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.project = nn.Sequential(
            nn.Linear(embed_dim * 5 + num_modalities, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(self, embeddings: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim != 2 or mask.shape[1] != self.num_modalities:
            raise ValueError(
                f"mask must have shape (B, {self.num_modalities}), got {tuple(mask.shape)}"
            )
        required = {"path", "rna", "clin"}
        missing = required - set(embeddings)
        if missing:
            raise ValueError(f"Missing required embeddings for MCAT-like fusion: {sorted(missing)}")

        path = embeddings["path"]
        rna = embeddings["rna"]
        clin = embeddings["clin"]
        batch_size = path.shape[0]

        path_seq = path.unsqueeze(1)
        rna_seq = rna.unsqueeze(1)
        path_context, path_attn = self.path_to_rna(query=path_seq, key=rna_seq, value=rna_seq)
        rna_context, rna_attn = self.rna_to_path(query=rna_seq, key=path_seq, value=path_seq)
        path_context = self.path_norm(path + path_context.squeeze(1))
        rna_context = self.rna_norm(rna + rna_context.squeeze(1))

        clin_gate = self.clin_gate(clin)
        interaction = path_context * rna_context
        difference = torch.abs(path_context - rna_context)
        gated_clin = clin * clin_gate
        mask_features = mask.to(path.device, path.dtype)

        self.last_attention_weights = torch.cat(
            [
                path_attn.reshape(batch_size, -1),
                rna_attn.reshape(batch_size, -1),
            ],
            dim=1,
        )
        fused = torch.cat(
            [path_context, rna_context, interaction, difference, gated_clin, mask_features],
            dim=1,
        )
        return self.project(fused)

