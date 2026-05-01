# Reproducibility Checklist

## Software

- Python 3.10+
- PyTorch
- NumPy, pandas, scikit-learn, lifelines, scipy
- OpenSlide-compatible backend for WSI processing

Install package dependencies with:

```bash
pip install -r requirements.txt
```

## Randomness

The primary configuration uses `seed: 42`. Five-fold cross-validation is patient-level and stratified by OS event status where possible.

## Leakage Control

The intended protocol fits the following only on the training fold:

- Omics feature selection.
- Omics scaling and imputation.
- Clinical feature scaling and categorical encodings.
- Survival time-bin definitions.
- Temperature calibration or threshold selection, when used.

External cohorts are inference-only and must not update model parameters or preprocessing statistics.

## Core Manuscript Analyses

| Analysis | Script |
| --- | --- |
| TCGA five-fold training | `scripts/run_crossval.py` |
| TCGA robustness scenarios | `scripts/evaluate_tcga.py` |
| CPTAC external evaluation | `scripts/evaluate_cptac.py` |
| SurGen external evaluation | `scripts/evaluate_surgen.py` |
| Missingness degradation curve | `scripts/jbi_missingness_degradation.py` |
| Missingness paired tests | `scripts/jbi_missingness_paired_stats.py` |
| RNA feature sensitivity | `scripts/jbi_rna_feature_sensitivity.py` |
| Model complexity and latency | `scripts/jbi_model_complexity.py` |
| Statistical reporting package | `scripts/build_statistical_package.py` |

## Expected Aggregate Outputs

The included `results/` directory provides aggregate tables corresponding to the submitted manuscript. Exact reruns can differ slightly depending on hardware, PyTorch/CUDA versions, and WSI feature-extraction backend.


