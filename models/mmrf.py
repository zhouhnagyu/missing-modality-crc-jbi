import torch
import torch.nn as nn
try:
    from omegaconf import DictConfig
except Exception:  # pragma: no cover - optional at runtime for type hints only
    from typing import Any as DictConfig

from .encoders import PathEncoder, RNAEncoder, ProtEncoder, ClinEncoder
from .prompt_generator import PromptGenerator
from .fusion import ConcatFusion, MCATLikeCoAttentionFusion, MeanFusion, ModalityAwareFusion
from .prediction_heads import SurvivalHead, ClassificationHead


class MMRF(nn.Module):
    """Missing-Modality Robust Fusion model.

    Full pipeline: encode 鈫?prompt 鈫?fuse 鈫?predict.

    Args:
        config: OmegaConf config with model section
    """

    MODALITY_NAMES = ["path", "rna", "prot", "clin"]

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        self.config = config
        model_cfg = config.model
        embed_dim = model_cfg.embed_dim
        self.modality_names = list(model_cfg.get("modality_names", self.MODALITY_NAMES))
        self.modality_to_index = {name: idx for idx, name in enumerate(self.modality_names)}

        clin_cfg = model_cfg.clin_encoder
        clin_input_dim = int(clin_cfg.get("input_dim", 10))

        self.encoders = nn.ModuleDict({
            "path": PathEncoder(
                input_dim=model_cfg.path_encoder.input_dim,
                hidden_dim=model_cfg.path_encoder.hidden_dim,
                attention_dim=model_cfg.path_encoder.attention_dim,
                embed_dim=embed_dim,
                pooling=str(model_cfg.path_encoder.get("pooling", "gated_attention")),
            ),
            "rna": RNAEncoder(
                input_dim=model_cfg.rna_encoder.input_dim,
                hidden_dims=list(model_cfg.rna_encoder.hidden_dims),
                embed_dim=embed_dim,
                dropout=model_cfg.rna_encoder.dropout,
            ),
            "prot": ProtEncoder(
                input_dim=model_cfg.prot_encoder.input_dim,
                hidden_dims=list(model_cfg.prot_encoder.hidden_dims),
                embed_dim=embed_dim,
                dropout=model_cfg.prot_encoder.dropout,
            ),
            "clin": ClinEncoder(
                input_dim=clin_input_dim,
                hidden_dim=clin_cfg.hidden_dim,
                embed_dim=embed_dim,
                dropout=clin_cfg.dropout,
            ),
        })

        prompt_cfg = model_cfg.prompt_generator
        self.use_prompt = bool(prompt_cfg.get("use_prompt", True))
        self.missing_strategy = str(prompt_cfg.get("missing_strategy", "prompt"))
        self.prompt_generator = PromptGenerator(
            embed_dim=embed_dim,
            num_modalities=model_cfg.num_modalities,
            modality_names=self.modality_names,
            hidden_dim=prompt_cfg.hidden_dim,
        )
        fusion_type = str(model_cfg.fusion.get("type", "cross_attention"))
        if fusion_type == "concat":
            self.fusion = ConcatFusion(
                embed_dim=embed_dim,
                num_modalities=model_cfg.num_modalities,
            )
        elif fusion_type == "mean":
            self.fusion = MeanFusion(
                embed_dim=embed_dim,
                num_modalities=model_cfg.num_modalities,
            )
        elif fusion_type == "mcat_like":
            self.fusion = MCATLikeCoAttentionFusion(
                embed_dim=embed_dim,
                num_heads=model_cfg.fusion.num_heads,
                num_modalities=model_cfg.num_modalities,
            )
        elif fusion_type == "cross_attention":
            self.fusion = ModalityAwareFusion(
                embed_dim=embed_dim,
                num_heads=model_cfg.fusion.num_heads,
                num_queries=model_cfg.fusion.num_queries,
                num_modalities=model_cfg.num_modalities,
                use_type_embedding=bool(model_cfg.fusion.get("use_type_embedding", True)),
                use_availability_embedding=bool(model_cfg.fusion.get("use_availability_embedding", True)),
            )
        else:
            raise ValueError(f"Unsupported fusion type: {fusion_type}")
        self.survival_head = SurvivalHead(
            input_dim=embed_dim,
            hidden_dim=model_cfg.survival_head.hidden_dim,
            num_time_bins=model_cfg.survival_head.num_time_bins,
            dropout=model_cfg.survival_head.dropout,
        )
        self.classification_head = ClassificationHead(
            input_dim=embed_dim,
            hidden_dim=model_cfg.classification_head.hidden_dim,
            tasks=dict(model_cfg.classification_head.tasks),
            dropout=model_cfg.classification_head.dropout,
        )
        self.classification_tasks = dict(self.classification_head.tasks)

    def _fill_missing_embeddings(
        self,
        encoded_embeddings: dict[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.use_prompt and self.missing_strategy == "prompt":
            return self.prompt_generator(encoded_embeddings, mask)

        batch_size = mask.shape[0]
        device = mask.device
        dtype = next(iter(encoded_embeddings.values())).dtype if encoded_embeddings else torch.float32
        if encoded_embeddings:
            device = next(iter(encoded_embeddings.values())).device

        zero_embedding = torch.zeros(
            batch_size,
            self.config.model.embed_dim,
            device=device,
            dtype=dtype,
        )
        available_mask = mask.to(device=device).bool()

        completed: dict[str, torch.Tensor] = {}
        if self.missing_strategy == "mean":
            stacked = []
            for name in self.modality_names:
                tensor = encoded_embeddings.get(name, zero_embedding)
                idx = self.modality_to_index[name]
                stacked.append(
                    torch.where(
                        available_mask[:, idx].unsqueeze(-1),
                        tensor,
                        torch.zeros_like(tensor),
                    )
                )
            stacked_embeddings = torch.stack(stacked, dim=1)
            counts = available_mask.sum(dim=1, keepdim=True).clamp_min(1).to(stacked_embeddings.dtype)
            mean_embedding = stacked_embeddings.sum(dim=1) / counts
        else:
            mean_embedding = zero_embedding

        for name in self.modality_names:
            idx = self.modality_to_index[name]
            real_embedding = encoded_embeddings.get(name, zero_embedding)
            fill_value = mean_embedding if self.missing_strategy == "mean" else torch.zeros_like(real_embedding)
            completed[name] = torch.where(
                available_mask[:, idx].unsqueeze(-1),
                real_embedding,
                fill_value,
            )

        return completed

    def forward(
        self,
        features: dict[str, torch.Tensor],
        mask: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        available_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            features: {modality_name: tensor} for available modalities
            mask: (B, 4) binary availability mask
            padding_mask: (B, N_patches) for WSI, optional

        Returns:
            {
                "hazard": (B, num_time_bins),
                "task_logits": {task_name: (B, num_classes)},
                "h_fused": (B, embed_dim),
                "embeddings": {name: (B, D)},
                "attention_weights": fusion attention weights,
                "real_embeddings": encoded modality embeddings from observed inputs,
                "prompted_embeddings": prompt-filled embeddings for masked modalities,
                "reconstruction_mask": per-modality boolean masks used for recon loss,
            }
        """
        # 1. Encode only available modalities
        # 2. Generate prompts for missing modalities
        # 3. Fuse all
        # 4. Predict
        if mask.ndim != 2 or mask.shape[1] != len(self.modality_names):
            raise ValueError(
                f"mask must have shape (B, {len(self.modality_names)}), got {tuple(mask.shape)}"
            )
        if available_mask is None:
            available_mask = mask
        if available_mask.ndim != 2 or available_mask.shape != mask.shape:
            raise ValueError(
                f"available_mask must have shape {tuple(mask.shape)}, got {tuple(available_mask.shape)}"
            )

        for name in self.modality_names:
            idx = self.modality_to_index[name]
            if bool(available_mask[:, idx].any()) and name not in features:
                raise ValueError(f"Missing feature tensor for modality '{name}'")

        encoded_embeddings: dict[str, torch.Tensor] = {}
        for name in self.modality_names:
            if name not in features:
                continue
            if name == "path":
                encoded_embeddings[name] = self.encoders[name](features[name], padding_mask=padding_mask)
            else:
                encoded_embeddings[name] = self.encoders[name](features[name])

        completed_embeddings = self._fill_missing_embeddings(encoded_embeddings, mask)
        reconstruction_mask = {
            name: available_mask[:, self.modality_to_index[name]].bool() & ~mask[:, self.modality_to_index[name]].bool()
            for name in self.modality_names
            if name in encoded_embeddings
        }
        prompted_embeddings = {
            name: completed_embeddings[name]
            for name, modality_mask in reconstruction_mask.items()
            if bool(modality_mask.any())
        }
        fused_representation = self.fusion(completed_embeddings, mask)
        classification_outputs = self.classification_head(fused_representation)

        output = {
            "hazard": self.survival_head(fused_representation),
            "task_logits": classification_outputs,
            "h_fused": fused_representation,
            "embeddings": completed_embeddings,
            "attention_weights": self.fusion.last_attention_weights,
            "real_embeddings": encoded_embeddings,
            "prompted_embeddings": prompted_embeddings,
            "reconstruction_mask": reconstruction_mask,
        }
        for task_name, logits in classification_outputs.items():
            output[f"{task_name}_logits"] = logits
        return output

