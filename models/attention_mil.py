import torch
import torch.nn as nn


class GatedAttentionPool(nn.Module):
    """Gated attention pooling for variable-length patch sequences.

    Implements: a_k = softmax(w^T (tanh(V h_k) * sigmoid(U h_k)))

    Args:
        input_dim: Dimension of input features
        hidden_dim: Dimension of attention hidden layer
    """

    def __init__(self, input_dim: int = 512, hidden_dim: int = 256) -> None:
        super().__init__()
        self.v = nn.Linear(input_dim, hidden_dim)
        self.u = nn.Linear(input_dim, hidden_dim)
        self.w = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h: torch.Tensor,
                padding_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: (B, N, D) patch features
            padding_mask: (B, N) True for padding positions

        Returns:
            pooled: (B, D) attention-pooled representation
            attention_weights: (B, N) normalized attention weights
        """
        if h.ndim != 3:
            raise ValueError(f"Expected h to have shape (B, N, D), got {tuple(h.shape)}")

        scores = self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))).squeeze(-1)

        if padding_mask is None:
            attention_weights = torch.softmax(scores, dim=1)
        else:
            if padding_mask.shape != scores.shape:
                raise ValueError(
                    "padding_mask must have shape (B, N) matching the first two "
                    f"dimensions of h, got {tuple(padding_mask.shape)} for {tuple(h.shape)}"
                )
            valid_mask = ~padding_mask.bool()
            masked_scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
            attention_weights = torch.softmax(masked_scores, dim=1)
            attention_weights = attention_weights * valid_mask.to(attention_weights.dtype)
            norm = attention_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            attention_weights = attention_weights / norm

        pooled = torch.sum(attention_weights.unsqueeze(-1) * h, dim=1)
        return pooled, attention_weights

