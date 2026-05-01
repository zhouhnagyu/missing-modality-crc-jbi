import torch
import torch.nn as nn


class PromptGenerator(nn.Module):
    """Generate surrogate embeddings for missing modalities.

    For each missing modality, uses a modality-specific MLP to produce
    a prompt embedding conditioned on available modality embeddings.

    Args:
        embed_dim: Dimension of modality embeddings
        num_modalities: Total number of modalities
        modality_names: Ordered list of modality names
        hidden_dim: Hidden dimension of prompt MLPs
    """

    def __init__(self, embed_dim: int = 256, num_modalities: int = 4,
                 modality_names: list[str] | None = None,
                 hidden_dim: int = 512) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_modalities = num_modalities
        self.modality_names = modality_names or ["path", "rna", "prot", "clin"]

        input_dim = (self.num_modalities - 1) * embed_dim
        self.prompt_mlps = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, embed_dim),
            )
            for name in self.modality_names
        })
        self.default_embeddings = nn.ParameterDict({
            name: nn.Parameter(torch.randn(embed_dim))
            for name in self.modality_names
        })

    def forward(self, embeddings: dict[str, torch.Tensor],
                mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Fill in missing modality embeddings with generated prompts.

        Args:
            embeddings: {modality_name: (B, D)} for available modalities only
            mask: (B, 4) binary mask, 1=available

        Returns:
            Updated embeddings dict with all modalities filled in.
            Missing modalities get generated prompt embeddings.
        """
        if mask.ndim != 2 or mask.shape[1] != self.num_modalities:
            raise ValueError(
                f"mask must have shape (B, {self.num_modalities}), got {tuple(mask.shape)}"
            )

        batch_size = mask.shape[0]
        device = mask.device
        dtype = None
        for tensor in embeddings.values():
            dtype = tensor.dtype
            device = tensor.device
            break
        if dtype is None:
            dtype = torch.float32

        prepared_embeddings: dict[str, torch.Tensor] = {}
        for idx, name in enumerate(self.modality_names):
            tensor = embeddings.get(name)
            if tensor is None:
                prepared_embeddings[name] = torch.zeros(batch_size, self.embed_dim, device=device, dtype=dtype)
                continue

            if tensor.shape != (batch_size, self.embed_dim):
                raise ValueError(
                    f"Embedding for modality '{name}' must have shape {(batch_size, self.embed_dim)}, "
                    f"got {tuple(tensor.shape)}"
                )
            prepared_embeddings[name] = tensor

        mask_bool = mask.to(device=device).bool()
        all_missing = ~mask_bool.any(dim=1, keepdim=True)
        completed_embeddings: dict[str, torch.Tensor] = {}

        for target_idx, target_name in enumerate(self.modality_names):
            prompt_inputs: list[torch.Tensor] = []
            for source_idx, source_name in enumerate(self.modality_names):
                if source_name == target_name:
                    continue
                source_tensor = prepared_embeddings[source_name]
                source_available = mask_bool[:, source_idx].unsqueeze(-1)
                prompt_inputs.append(
                    torch.where(
                        source_available,
                        source_tensor,
                        torch.zeros_like(source_tensor),
                    )
                )

            prompt_input = torch.cat(prompt_inputs, dim=-1)
            prompt_embedding = self.prompt_mlps[target_name](prompt_input)
            default_embedding = self.default_embeddings[target_name].unsqueeze(0).expand(batch_size, -1)
            generated_embedding = torch.where(all_missing, default_embedding, prompt_embedding)

            target_available = mask_bool[:, target_idx].unsqueeze(-1)
            completed_embeddings[target_name] = torch.where(
                target_available,
                prepared_embeddings[target_name],
                generated_embedding,
            )

        return completed_embeddings

