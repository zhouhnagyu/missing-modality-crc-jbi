# Missing-Modality-Aware Multimodal Fusion for CRC Prognosis

Code release for the manuscript:

**A Missing-Modality-Aware Framework for Colorectal Cancer Prognosis Under Incomplete Multimodal Data**

This repository contains the model code, training/evaluation scripts, configuration files, and aggregate result tables used for a colorectal cancer (CRC) missing-modality multimodal prognosis study developed on TCGA-COAD/READ and externally assessed on CPTAC-COAD and SurGen.

## Scope

The code implements a missing-modality-aware multimodal fusion framework with:

- Gated-attention MIL pathology encoder for whole-slide image (WSI) features.
- Self-normalizing RNA and proteomics encoders.
- Clinical covariate encoder.
- Prompt-based completion for missing modality embeddings.
- Modality-aware cross-attention fusion.
- Survival and molecular-marker prediction heads.
- Curriculum-style training-time modality masking.

## Repository Layout

```text
configs/              Reproducible experiment configurations.
datasets/             Dataset loaders and multimodal sample assembly.
evaluation/           Survival, classification, calibration, and robustness metrics.
interpretability/     SHAP/importance/pathway and WSI evidence utilities.
models/               Encoders, prompt generator, fusion module, and prediction heads.
results/              Aggregate, non-restricted result tables used in the manuscript.
scripts/              Training, evaluation, ablation, and manuscript-evidence scripts.
tests/                Lightweight model and pipeline tests.
trainers/             Training loop, losses, and missing-modality mask generation.
utils/                Clinical, omics, WSI, and metric helper functions.
```

Raw slides, omics matrices, clinical spreadsheets, extracted WSI features, model checkpoints, and patient-level restricted files are not included.

## Installation

```bash
conda create -n mmrf_crc python=3.10 -y
conda activate mmrf_crc
pip install -r requirements.txt
```

The full WSI preprocessing pipeline also requires an OpenSlide-compatible backend. GPU execution is recommended for WSI feature extraction and model training.

## Data

All source cohorts are publicly available from their original providers:

- TCGA-COAD/READ: Genomic Data Commons and Cancer Digital Slide Archive.
- CPTAC-COAD: CPTAC Data Portal and Imaging Data Commons.
- SurGen: public GigaScience/GigaDB release.

Edit the path placeholders in `configs/*.yaml` to point to local processed data folders. See `DATA_AVAILABILITY.md` for details.

## Main Reproduction Commands

Train TCGA five-fold models:

```bash
python scripts/run_crossval.py --config configs/default.yaml
```

Evaluate predefined missing-modality scenarios:

```bash
python scripts/evaluate_tcga.py --config configs/default.yaml
```

Run continuous missingness degradation experiments:

```bash
python scripts/jbi_missingness_degradation.py --config configs/default.yaml
```

Run ablation summaries and paired statistics:

```bash
python scripts/run_ablation.py --config configs/default.yaml
python scripts/jbi_missingness_paired_stats.py
python scripts/statistical_tests.py
```

Profile parameter count and inference latency:

```bash
python scripts/jbi_model_complexity.py --config configs/default.yaml
```

External evaluation scripts:

```bash
python scripts/evaluate_cptac.py --config configs/default.yaml
python scripts/evaluate_surgen.py --config configs/default.yaml
```

## Included Aggregate Results

The `results/` directory contains aggregate CSV/JSON outputs supporting the submitted manuscript, including:

- TCGA five-fold OS performance and robustness tables.
- Missingness degradation summaries from 0% to 90% random modality dropout.
- Ablation and paired statistical tests.
- Model complexity and inference-latency summaries.
- RNA feature sensitivity summaries.
- CPTAC and SurGen external evaluation summaries.

Patient-level raw data, extracted embeddings, and controlled-access files are intentionally excluded.

## Citation

If this code is useful, please cite the associated manuscript after publication. A formal citation and DOI will be added after acceptance.

## Contact

Correspondence: Yaying Yang, 100500@cqmu.edu.cn  
Co-author contact: Yujia Yang, Yujiayoungg7@163.com


