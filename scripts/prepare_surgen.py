"""Prepare SurGen embeddings and labels for external evaluation.

This script converts the official SurGen release into the project's processed
format under ``data/processed/surgen``.

Outputs:
    - data/processed/surgen/wsi_features/*.pt
    - data/processed/surgen/wsi_manifest.csv
    - data/processed/surgen/labels.pt
    - data/processed/surgen/surgen_task_metadata.csv

Notes:
    - SurGen provides case-level binary 5-year survival labels rather than
      continuous OS time/event labels. We therefore store ``survival_5y`` and
      evaluate it as an external binary task instead of a C-index endpoint.
    - Patch embeddings are distributed as per-slide Zarr stores. When a case
      has multiple slides, this script concatenates their patch embeddings into
      a single case-level feature bag so that inference stays case-level.
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

LABEL_COLUMNS = ("survival_5y", "kras", "braf", "nras", "mmr_msi")


def _normalize_case_id(value: object) -> str:
    text = str(value).strip()
    if not text or text.upper() == "NAN":
        return ""
    stem = Path(text).stem
    stem = re.sub(r"_(\d+)$", "", stem)
    stem = re.sub(r"(T)0+(\d+)$", r"\1\2", stem, flags=re.IGNORECASE)
    return stem


def _parse_binary_label(value: object, *, positive: set[str], negative: set[str]) -> int:
    text = str(value).strip()
    if not text or text.upper() in {"NAN", "NA", "NONE", "FAIL", "UNKNOWN"}:
        return -1
    normalized = text.upper()
    if normalized in positive:
        return 1
    if normalized in negative:
        return 0
    try:
        numeric = int(float(text))
    except Exception:
        return -1
    if numeric == 1:
        return 1
    if numeric == 0:
        return 0
    return -1


def _parse_survival_5y(value: object) -> int:
    return _parse_binary_label(
        value,
        positive={"1", "DIED WITHIN 5Y"},
        negative={"0", "SURVIVED 5Y"},
    )


def _parse_mutation(value: object) -> int:
    return _parse_binary_label(
        value,
        positive={"1", "M", "MUT", "MUTATED"},
        negative={"0", "WT", "WILDTYPE", "WILD-TYPE"},
    )


def _parse_msi(value: object) -> int:
    return _parse_binary_label(
        value,
        positive={"1", "MSI/DMMR", "MMR LOSS", "DMMR", "MSI"},
        negative={"0", "MSS/PMMR", "NO MMR LOSS", "PMMR", "MSS"},
    )


def _split_from_filename(path: Path) -> str:
    lower = path.stem.lower()
    if "validate" in lower:
        return "validate"
    if "train" in lower:
        return "train"
    if "test" in lower:
        return "test"
    return "unspecified"


def _ensure_extracted(zip_path: Path, extract_dir: Path) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing SurGen archive: {zip_path}")
    completion_flag = extract_dir / ".extract_complete"
    if completion_flag.exists() and any(extract_dir.glob("**/*.zarr")):
        logger.info("Using existing extracted SurGen embeddings at %s", extract_dir)
        return

    extract_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s to %s", zip_path, extract_dir)
    failures: list[dict[str, str]] = []
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        total = len(members)
        for idx, member in enumerate(members, start=1):
            if idx % 5000 == 0 or idx == total:
                logger.info("Extraction progress: %d / %d members", idx, total)
            target_path = extract_dir / member.filename
            if target_path.exists():
                continue
            try:
                archive.extract(member, extract_dir)
            except Exception as exc:  # pragma: no cover - best-effort recovery path
                failures.append({"member": member.filename, "error": repr(exc)})
    if failures:
        pd.DataFrame(failures).to_csv(extract_dir / "extraction_failures.csv", index=False)
        logger.warning("Extraction completed with %d member failures; details saved to %s", len(failures), extract_dir / "extraction_failures.csv")
    completion_flag.write_text("done\n", encoding="utf-8")
    logger.info("Extraction pass complete")


def _discover_zarr_dirs(extract_dir: Path) -> dict[str, list[Path]]:
    case_to_stores: dict[str, list[Path]] = defaultdict(list)
    zarr_dirs = sorted(path for path in extract_dir.rglob("*.zarr") if path.is_dir())
    if not zarr_dirs:
        raise FileNotFoundError(f"No .zarr directories found under {extract_dir}")

    for zarr_dir in zarr_dirs:
        case_id = _normalize_case_id(zarr_dir.name)
        if case_id:
            case_to_stores[case_id].append(zarr_dir)

    logger.info("Discovered %d zarr slide stores covering %d cases", len(zarr_dirs), len(case_to_stores))
    return dict(case_to_stores)


def _load_zarr_payload(zarr_dir: Path) -> tuple[np.ndarray, np.ndarray | None]:
    store = zarr.open_group(str(zarr_dir), mode="r")
    if "features" not in store:
        raise KeyError(f"{zarr_dir} does not contain a 'features' array")
    features = np.asarray(store["features"], dtype=np.float32)
    coords = np.asarray(store["coords"]) if "coords" in store else None
    return features, coords


def _task_metadata_from_repo(repo_dir: Path, feature_case_ids: set[str]) -> pd.DataFrame:
    csv_dir = repo_dir / "reproducibility" / "dataset_csv"
    if not csv_dir.exists():
        raise FileNotFoundError(f"Missing SurGen dataset_csv directory: {csv_dir}")

    metadata = pd.DataFrame(index=sorted(feature_case_ids))
    metadata.index.name = "sample_id"
    metadata["subcohort"] = metadata.index.to_series().str.extract(r"^(SR\d+)", expand=False).fillna("")
    for label_name in LABEL_COLUMNS:
        metadata[label_name] = -1
        metadata[f"{label_name}_split"] = ""

    task_specs = [
        ("survival_5y", list(csv_dir.glob("SR386_5y_sur_*.csv")), _parse_survival_5y),
        ("kras", list(csv_dir.glob("SR386_kras_*.csv")) + list(csv_dir.glob("SR1482_*_kras.csv")), _parse_mutation),
        ("braf", list(csv_dir.glob("SR386_braf_*.csv")) + list(csv_dir.glob("SR1482_*_braf.csv")), _parse_mutation),
        ("nras", list(csv_dir.glob("SR386_nras_*.csv")) + list(csv_dir.glob("SR1482_*_nras.csv")), _parse_mutation),
        ("mmr_msi", list(csv_dir.glob("SurGen_msi_*.csv")), _parse_msi),
    ]

    for label_name, paths, parser in task_specs:
        for path in sorted(paths):
            split_name = _split_from_filename(path)
            frame = pd.read_csv(path)
            for row in frame.to_dict(orient="records"):
                sample_id = _normalize_case_id(row.get("case_id"))
                if not sample_id or sample_id not in metadata.index:
                    continue
                parsed = parser(row.get("label"))
                current = int(metadata.at[sample_id, label_name])
                if current == -1 and parsed != -1:
                    metadata.at[sample_id, label_name] = parsed
                if not metadata.at[sample_id, f"{label_name}_split"]:
                    metadata.at[sample_id, f"{label_name}_split"] = split_name

    metadata = metadata.reset_index()
    return metadata


def _write_case_level_features(
    case_to_stores: dict[str, list[Path]],
    output_dir: Path,
) -> pd.DataFrame:
    wsi_dir = output_dir / "wsi_features"
    wsi_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    unreadable_rows: list[dict[str, str]] = []
    for case_id, stores in sorted(case_to_stores.items()):
        feature_blocks: list[np.ndarray] = []
        coord_blocks: list[np.ndarray] = []
        slide_names: list[str] = []
        patch_counts: list[int] = []

        for zarr_dir in sorted(stores):
            try:
                features, coords = _load_zarr_payload(zarr_dir)
            except Exception as exc:  # pragma: no cover - depends on partial archive corruption
                unreadable_rows.append(
                    {
                        "sample_id": case_id,
                        "zarr_store": str(zarr_dir),
                        "error": repr(exc),
                    }
                )
                continue
            feature_blocks.append(features)
            if coords is not None:
                coord_blocks.append(np.asarray(coords))
            slide_names.append(zarr_dir.stem)
            patch_counts.append(int(features.shape[0]))

        if not feature_blocks:
            continue

        case_features = np.concatenate(feature_blocks, axis=0) if len(feature_blocks) > 1 else feature_blocks[0]
        coords_tensor = None
        if coord_blocks and len(coord_blocks) == len(feature_blocks):
            case_coords = np.concatenate(coord_blocks, axis=0) if len(coord_blocks) > 1 else coord_blocks[0]
            coords_tensor = torch.as_tensor(case_coords)

        save_path = wsi_dir / f"{case_id}.pt"
        torch.save(
            {
                "features": torch.as_tensor(case_features, dtype=torch.float32),
                "coords": coords_tensor,
                "slide_ids": slide_names,
                "slide_patch_counts": torch.tensor(patch_counts, dtype=torch.long),
            },
            save_path,
        )
        rows.append(
            {
                "sample_id": case_id,
                "slide_count": len(slide_names),
                "slide_ids": ";".join(slide_names),
                "n_patches": int(case_features.shape[0]),
                "feature_dim": int(case_features.shape[1]),
                "save_path": str(save_path.resolve()),
            }
        )

    manifest = pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)
    manifest.to_csv(output_dir / "wsi_manifest.csv", index=False)
    if unreadable_rows:
        pd.DataFrame(unreadable_rows).to_csv(output_dir / "surgen_unreadable_stores.csv", index=False)
        logger.warning(
            "Skipped %d unreadable SurGen slide stores across %d cases",
            len(unreadable_rows),
            pd.DataFrame(unreadable_rows)["sample_id"].nunique(),
        )
    logger.info("Wrote case-level SurGen features for %d cases", len(manifest))
    return manifest


def _write_labels(metadata: pd.DataFrame, output_dir: Path) -> None:
    sample_ids = metadata["sample_id"].tolist()
    payload: dict[str, object] = {"sample_ids": sample_ids}
    for label_name in LABEL_COLUMNS:
        payload[label_name] = torch.tensor(metadata[label_name].to_numpy(dtype=np.int64), dtype=torch.long)
    torch.save(payload, output_dir / "labels.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--archive", type=str, default="/path/to/public_crc_datasets/surgen/SurGen_UNI_patch_embeddings.zip")
    parser.add_argument("--extract-dir", type=str, default="/path/to/public_crc_datasets/surgen/emb")
    parser.add_argument("--repo-dir", type=str, default="/path/to/public_crc_datasets/surgen_repo")
    parser.add_argument("--processed-dir", type=str, default="data/processed/surgen")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    _ = config  # Retained so the script follows the project config entrypoint pattern.

    archive_path = Path(args.archive).expanduser().resolve()
    extract_dir = Path(args.extract_dir).expanduser().resolve()
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    processed_dir = (PROJECT_ROOT / args.processed_dir).resolve() if not Path(args.processed_dir).is_absolute() else Path(args.processed_dir).resolve()
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_extract:
        _ensure_extracted(archive_path, extract_dir)

    case_to_stores = _discover_zarr_dirs(extract_dir)
    manifest = _write_case_level_features(case_to_stores, processed_dir)
    metadata = _task_metadata_from_repo(repo_dir, set(manifest["sample_id"]))
    metadata = metadata.merge(
        manifest[["sample_id", "slide_count", "n_patches", "feature_dim"]],
        on="sample_id",
        how="left",
    )
    metadata.to_csv(processed_dir / "surgen_task_metadata.csv", index=False)
    _write_labels(metadata, processed_dir)

    summary = {
        "n_cases_with_features": int(len(manifest)),
        "n_survival_5y": int((metadata["survival_5y"] != -1).sum()),
        "n_kras": int((metadata["kras"] != -1).sum()),
        "n_braf": int((metadata["braf"] != -1).sum()),
        "n_nras": int((metadata["nras"] != -1).sum()),
        "n_mmr_msi": int((metadata["mmr_msi"] != -1).sum()),
    }
    logger.info("Prepared SurGen processed payload: %s", summary)


if __name__ == "__main__":
    main()

