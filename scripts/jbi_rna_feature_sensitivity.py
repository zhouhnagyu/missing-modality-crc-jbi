"""Prepare or run RNA feature-count sensitivity experiments.

This script creates isolated processed-data/config/output directories for
500/1000/2000 RNA-feature sensitivity runs by subsetting the existing
2000-feature TCGA matrix. It deliberately does not overwrite the primary
`data/processed` or `outputs` folders.

The 5000-feature setting should be generated from raw RNA expression files via
`scripts/preprocess_omics.py` with `data.rna.n_features=5000`; it is not derived
from the existing 2000-feature matrix.

Examples:
    python scripts/jbi_rna_feature_sensitivity.py --mode prepare
    python scripts/jbi_rna_feature_sensitivity.py --mode run --feature-counts 500,1000

Outputs:
    configs/generated/jbi_rna_features_{n}.yaml
    data/processed_rna_features_{n}/tcga/
    outputs/rna_feature_sensitivity/rna_{n}/
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _copytree_if_needed(src: Path, dst: Path) -> None:
    if not src.exists() or dst.exists():
        return
    shutil.copytree(src, dst)


def _subset_rna_features(src_path: Path, dst_path: Path, n_features: int) -> None:
    payload = torch.load(src_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "features" not in payload or "sample_ids" not in payload:
        raise ValueError(f"Unsupported RNA feature payload: {src_path}")
    features = torch.as_tensor(payload["features"], dtype=torch.float32)
    if n_features > features.shape[1]:
        raise ValueError(
            f"Cannot derive {n_features} features from existing matrix with {features.shape[1]} columns. "
            "Run full raw-RNA preprocessing for larger feature counts."
        )
    subset = {
        "sample_ids": payload["sample_ids"],
        "features": features[:, :n_features].clone(),
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(subset, dst_path)


def _subset_gene_names(src_path: Path, dst_path: Path, n_features: int) -> None:
    names = json.loads(src_path.read_text(encoding="utf-8"))
    dst_path.write_text(json.dumps(names[:n_features], indent=2), encoding="utf-8")


def prepare_one(base_config_path: Path, n_features: int) -> Path:
    base_config = OmegaConf.load(base_config_path)
    source_root = Path(base_config.data.processed_dir) / "tcga"
    processed_root = Path(f"data/processed_rna_features_{n_features}")
    target_root = processed_root / "tcga"
    target_root.mkdir(parents=True, exist_ok=True)

    for filename in ["clinical_features.pt", "labels.pt", "cv_splits.json", "wsi_manifest.csv"]:
        shutil.copy2(source_root / filename, target_root / filename)
    _copytree_if_needed(source_root / "wsi_features", target_root / "wsi_features")
    _subset_rna_features(source_root / "rna_features.pt", target_root / "rna_features.pt", n_features)
    _subset_gene_names(source_root / "rna_gene_names.json", target_root / "rna_gene_names.json", n_features)

    config = OmegaConf.create(OmegaConf.to_container(base_config, resolve=False))
    config.data.processed_dir = str(processed_root)
    config.data.rna.n_features = int(n_features)
    config.model.rna_encoder.input_dim = int(n_features)
    config.output_dir = str(Path("outputs") / "rna_feature_sensitivity" / f"rna_{n_features}")
    config_path = Path("configs/generated") / f"jbi_rna_features_{n_features}.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, config_path)
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default="configs/default.yaml")
    parser.add_argument("--feature-counts", default="500,1000,2000")
    parser.add_argument("--mode", choices=["prepare", "run"], default="prepare")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    counts = [int(token.strip()) for token in args.feature_counts.split(",") if token.strip()]
    config_paths = [prepare_one(Path(args.base_config), count) for count in counts]
    for path in config_paths:
        print(f"prepared {path}", flush=True)

    if args.mode == "run":
        for path in config_paths:
            print(f"running 5-fold cross-validation for {path}", flush=True)
            subprocess.run([args.python, "scripts/run_crossval.py", "--config", str(path)], check=True)


if __name__ == "__main__":
    main()

