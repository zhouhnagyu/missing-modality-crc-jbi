# Data Availability

This repository does not redistribute raw patient data, whole-slide images, controlled-access molecular files, extracted WSI feature tensors, or trained checkpoints.

## Public Source Data

- **TCGA-COAD/READ**: clinical, transcriptomic, mutation, and WSI data are available through the Genomic Data Commons, GDC Legacy Archive, and Cancer Digital Slide Archive, subject to the providers' access policies.
- **CPTAC-COAD**: omics, clinical, and imaging data are available through the CPTAC Data Portal, The Cancer Imaging Archive, and Imaging Data Commons.
- **SurGen**: CRC WSI and annotation resources are available from the public SurGen/GigaScience release.

## Derived Materials Included Here

The repository includes only aggregate, non-restricted outputs needed to audit manuscript claims:

- Cross-validation performance summaries.
- Missing-modality degradation summaries.
- Ablation and statistical-test summaries.
- Model-complexity summaries.
- External cohort aggregate summaries.

## Local Data Setup

Users should download source data from the official providers and prepare local processed directories with the expected structure used by the dataset loaders. After processing, update the path placeholders in `configs/default.yaml`, `configs/ctranspath.yaml`, and generated sensitivity configs.

Example placeholders:

```yaml
data:
  raw_dirs:
    tcga: /path/to/tcga_omics
    cptac: /path/to/cptac_omics
  wsi_dirs:
    tcga: /path/to/tcga_wsi
    cptac: /path/to/cptac_wsi
```

For reproducibility, all model fitting, normalization, imputation, and feature-selection statistics should be fit within each TCGA training fold only.


