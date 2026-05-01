# Upload Instructions

The local Git repository has already been initialized and committed.

Repository name:

```text
missing-modality-crc-jbi
```

Intended public URL:

```text
https://github.com/zhouhnagyu/missing-modality-crc-jbi
```

## Option A: GitHub Website

1. Log in to GitHub as `zhouhnagyu`.
2. Create a new public repository named `missing-modality-crc-jbi`.
3. Do not initialize it with a README, license, or `.gitignore` because these files already exist locally.
4. From this folder, run:

```bash
git push -u origin main
```

## Option B: GitHub CLI

If GitHub CLI is installed and authenticated:

```bash
gh repo create zhouhnagyu/missing-modality-crc-jbi --public --source . --remote origin --push
```

## Verification

After upload, check that the GitHub page shows:

- `README.md`
- `DATA_AVAILABILITY.md`
- `REPRODUCIBILITY.md`
- `configs/`
- `models/`
- `scripts/`
- `results/`

The repository should not contain raw data, WSI feature tensors, model checkpoints, or controlled-access patient-level files.

