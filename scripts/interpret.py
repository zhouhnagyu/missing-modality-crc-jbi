"""Run all interpretability analyses.

Usage:
    python scripts/interpret.py --config configs/default.yaml --cohort tcga
    python scripts/interpret.py --config configs/default.yaml --cohort cptac
    python scripts/interpret.py --config configs/default.yaml --cohort surgen
    python scripts/interpret.py --config configs/default.yaml --all
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.cptac_dataset import CPTACDataset
from datasets.surgen_dataset import SurGenDataset
from datasets.tcga_dataset import TCGADataset
from interpretability.feature_importance import (
    compute_gene_importance,
    compute_shap_values,
    extract_attention_maps,
)
from interpretability.modality_interaction import (
    modality_attention_matrix,
    modality_contribution,
    prompt_quality_assessment,
    sample_modality_importance,
)
from interpretability.pathway_analysis import pathway_stability_analysis, run_gsea
from interpretability.visualization import (
    plot_gene_importance,
    plot_gsea_results,
    plot_modality_attention_matrix,
    plot_modality_contribution,
    plot_prompt_quality_tsne,
)
from models.mmrf import MMRF

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DATASET_REGISTRY = {
    "tcga": TCGADataset,
    "cptac": CPTACDataset,
    "surgen": SurGenDataset,
}


def _load_first_model(config, checkpoint_dir: Path) -> MMRF:
    checkpoint_paths = sorted(checkpoint_dir.rglob("best_model.pt"))
    if not checkpoint_paths:
        raise FileNotFoundError(f"No best_model.pt found under {checkpoint_dir}")
    checkpoint = torch.load(checkpoint_paths[0], map_location="cpu", weights_only=False)
    model = MMRF(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def run_interpretability(cohort: str, config) -> None:
    """Run full interpretability pipeline for one cohort."""
    checkpoint_dir = Path(config.logging.save_dir)
    model = _load_first_model(config, checkpoint_dir)
    dataset = DATASET_REGISTRY[cohort](Path(config.data.processed_dir) / cohort)

    results_dir = Path("interpretability/results") / cohort
    figures_dir = Path("interpretability/figures") / cohort
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    attention_maps = extract_attention_maps(model, dataset, device=str(config.device))
    npy_path = results_dir / "fusion_attention.npy"
    if attention_maps["fusion_attention"].size:
        np.save(npy_path, attention_maps["fusion_attention"])

    gsea_df = pd.DataFrame()
    if "rna" in getattr(dataset, "modalities", []):
        gene_names = getattr(dataset, "rna_feature_names", [f"gene_{idx}" for idx in range(int(config.data.rna.n_features))])
        gene_importance = compute_gene_importance(model, dataset, gene_names, method="ig", device=str(config.device))
        gene_importance.to_csv(results_dir / "gene_importance.csv", index=False)
        plot_gene_importance(gene_importance, save_path=figures_dir / "gene_importance.pdf")

        shap_values = compute_shap_values(
            model,
            dataset,
            feature_names={
                "rna": gene_names,
                "prot": getattr(dataset, "prot_feature_names", [f"prot_{idx}" for idx in range(int(config.data.prot.n_features))]),
            },
            device=str(config.device),
        )
        for modality, values in shap_values.items():
            if values.size:
                pd.DataFrame(values).to_csv(results_dir / f"{modality}_shap_values.csv", index=False)

        gsea_df = run_gsea(gene_importance, gene_sets=config.interpretability.gsea_gene_sets[0])
        gsea_df.to_csv(results_dir / "gsea.csv", index=False)
        plot_gsea_results(gsea_df, save_path=figures_dir / "gsea_results.pdf")

    attn_matrix = modality_attention_matrix(model, dataset, device=str(config.device))
    plot_modality_attention_matrix(attn_matrix, save_path=figures_dir / "modality_attention.pdf")

    contribution_df = modality_contribution(model, dataset, device=str(config.device))
    contribution_df.to_csv(results_dir / "modality_contribution.csv", index=False)
    plot_modality_contribution(contribution_df, save_path=figures_dir / "modality_contribution.pdf")

    prompt_quality = prompt_quality_assessment(model, dataset, device=str(config.device))
    pd.DataFrame(
        {"modality": list(prompt_quality["prediction_correlation"].keys()),
         "prediction_correlation": list(prompt_quality["prediction_correlation"].values())}
    ).to_csv(results_dir / "prompt_quality.csv", index=False)
    plot_prompt_quality_tsne(
        {name: coords["real"] for name, coords in prompt_quality["tsne_coords"].items()},
        {name: coords["prompted"] for name, coords in prompt_quality["tsne_coords"].items()},
        np.asarray(cms_labels),
        save_path=figures_dir / "prompt_quality_tsne.pdf",
    )

    sample_importance = sample_modality_importance(model, dataset, device=str(config.device))
    sample_importance.to_csv(results_dir / "sample_modality_importance.csv", index=False)

    if not gsea_df.empty:
        stability = pathway_stability_analysis(gsea_df, gsea_df.copy())
        pd.DataFrame([stability]).to_csv(results_dir / "pathway_stability.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--cohort", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    config.logging.save_dir = args.checkpoint_dir

    if args.all:
        cohorts = ["tcga", "cptac", "surgen"]
    else:
        cohorts = [args.cohort]

    for cohort in cohorts:
        logger.info("Running interpretability analysis for %s", cohort)
        run_interpretability(cohort, config)


if __name__ == "__main__":
    main()

