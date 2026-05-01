"""Download and organize public CRC datasets into a single directory.

This script consolidates the public data required by the project:
1. TCGA-COAD/READ pathology slides, RNA STAR counts, MAF, and clinical metadata
2. CPTAC colon omics tables (clinical, transcriptomics, proteomics, phosphoproteomics, mutations)
3. TCIA CPTAC-COAD pathology collection metadata and public download link

Notes:
- If an existing TCGA raw slide directory is available, the script creates a
  junction inside the target root instead of copying hundreds of gigabytes.
- TCIA CPTAC-COAD whole-slide downloads are exposed publicly through an IBM
  Aspera package link. This script saves the official package URL and page
  metadata locally; actual package transfer still depends on Aspera tooling.

Usage:
    python scripts/download_public_crc_datasets.py
    python scripts/download_public_crc_datasets.py --root /path/to/public_crc_datasets
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


PUBLIC_MANIFEST_DIR = PROJECT_ROOT / "data" / "public_manifests" / "tcga_crc"
TCGA_RNA_MANIFEST = PUBLIC_MANIFEST_DIR / "rna_star_counts.csv"
TCGA_MAF_MANIFEST = PUBLIC_MANIFEST_DIR / "masked_somatic_mutation.csv"
TCGA_CLINICAL_CASES = PUBLIC_MANIFEST_DIR / "clinical_cases.csv"
TCGA_SUMMARY = PUBLIC_MANIFEST_DIR / "summary.csv"
TCGA_EXISTING_RAW = Path(r"/path/to/tcga_wsi")
DEFAULT_ROOT = Path(r"/path/to/public_crc_datasets")
TCIA_CPTAC_COAD_PAGE = "https://www.cancerimagingarchive.net/collection/cptac-coad/"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_unlink(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        path.unlink()
    elif path.exists():
        raise FileExistsError(f"{path} already exists and is not a link")


def _create_junction(link_path: Path, target_path: Path) -> None:
    if link_path.exists():
        if link_path.resolve() == target_path.resolve():
            return
        _safe_unlink(link_path)

    link_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "cmd",
            "/c",
            "mklink",
            "/J",
            str(link_path),
            str(target_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _download_file(url: str, destination: Path, timeout: int = 300) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return {"path": str(destination), "status": "skipped"}

    temp_path = destination.with_suffix(destination.suffix + ".partial")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with temp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    temp_path.replace(destination)
    return {"path": str(destination), "status": "downloaded"}


def _download_manifest_files(
    manifest_path: Path,
    output_dir: Path,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    table = pd.read_csv(manifest_path)
    records = table[["file_name", "download_url"]].to_dict(orient="records")
    results: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_download_file, record["download_url"], output_dir / record["file_name"]): record
            for record in records
        }
        for future in as_completed(futures):
            record = futures[future]
            try:
                result = future.result()
                result["file_name"] = record["file_name"]
                results.append(result)
            except Exception as exc:  # pragma: no cover - network failures are environment-dependent
                results.append(
                    {
                        "file_name": record["file_name"],
                        "status": "failed",
                        "error": str(exc),
                    }
                )
    return sorted(results, key=lambda row: row["file_name"])


def _copy_tcga_metadata(tcga_root: Path) -> None:
    meta_dir = _ensure_dir(tcga_root / "metadata")
    shutil.copy2(TCGA_CLINICAL_CASES, meta_dir / TCGA_CLINICAL_CASES.name)
    shutil.copy2(TCGA_SUMMARY, meta_dir / TCGA_SUMMARY.name)
    shutil.copy2(TCGA_RNA_MANIFEST, meta_dir / TCGA_RNA_MANIFEST.name)
    shutil.copy2(TCGA_MAF_MANIFEST, meta_dir / TCGA_MAF_MANIFEST.name)


def _download_tcga_public_data(tcga_root: Path, max_workers: int) -> dict[str, Any]:
    _copy_tcga_metadata(tcga_root)

    downloads_dir = _ensure_dir(tcga_root / "downloads")
    rna_dir = _ensure_dir(downloads_dir / "rna_star_counts")
    maf_dir = _ensure_dir(downloads_dir / "masked_somatic_mutation")

    rna_results = _download_manifest_files(TCGA_RNA_MANIFEST, rna_dir, max_workers=max_workers)
    maf_results = _download_manifest_files(TCGA_MAF_MANIFEST, maf_dir, max_workers=max_workers)

    with (downloads_dir / "rna_download_report.json").open("w", encoding="utf-8") as handle:
        json.dump(rna_results, handle, indent=2)
    with (downloads_dir / "maf_download_report.json").open("w", encoding="utf-8") as handle:
        json.dump(maf_results, handle, indent=2)

    return {
        "rna_files": len(rna_results),
        "rna_failed": sum(row["status"] == "failed" for row in rna_results),
        "maf_files": len(maf_results),
        "maf_failed": sum(row["status"] == "failed" for row in maf_results),
    }


def _export_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t")


def _download_cptac_omics(cptac_root: Path) -> dict[str, Any]:
    import cptac
    from cptac.file_download import get_dataset_path

    # Older public cptac releases still call DataFrame.append, which was removed in pandas 2.x.
    if not hasattr(pd.DataFrame, "append") and hasattr(pd.DataFrame, "_append"):
        pd.DataFrame.append = pd.DataFrame._append  # type: ignore[attr-defined]

    cptac.download("colon")
    source_root = Path(get_dataset_path("colon"))
    raw_copy_dir = _ensure_dir(cptac_root / "omics_raw_package")
    exported_dir = _ensure_dir(cptac_root / "omics_tables")

    if raw_copy_dir.exists():
        shutil.rmtree(raw_copy_dir)
    shutil.copytree(source_root, raw_copy_dir)

    colon = cptac.Colon(no_internet=True)
    export_map = {
        "clinical": colon.get_clinical(),
        "transcriptomics": colon.get_transcriptomics(),
        "proteomics": colon.get_proteomics(),
        "phosphoproteomics": colon.get_phosphoproteomics(),
        "somatic_mutation": colon.get_somatic_mutation(),
        "somatic_mutation_binary": colon.get_somatic_mutation_binary(),
        "miRNA": colon.get_miRNA(),
    }
    for name, df in export_map.items():
        _export_dataframe(df, exported_dir / f"{name}.tsv")

    return {
        "raw_package_dir": str(raw_copy_dir),
        "tables_exported": sorted(export_map.keys()),
    }


def _save_tcia_cptac_coad_metadata(cptac_root: Path) -> dict[str, Any]:
    tcia_dir = _ensure_dir(cptac_root / "tcia_cptac_coad")
    response = requests.get(TCIA_CPTAC_COAD_PAGE, timeout=120)
    response.raise_for_status()
    html_text = response.text
    (tcia_dir / "collection_page.html").write_text(html_text, encoding="utf-8")

    aspera_marker = 'href="https://faspex.cancerimagingarchive.net/aspera/faspex/public/package?context='
    start = html_text.find(aspera_marker)
    aspera_url = None
    if start != -1:
        start += len('href="')
        end = html_text.find('"', start)
        aspera_url = html.unescape(html_text[start:end])
        (tcia_dir / "aspera_package_url.txt").write_text(aspera_url + "\n", encoding="utf-8")
        package_page = requests.get(aspera_url, timeout=120)
        package_page.raise_for_status()
        (tcia_dir / "aspera_package_page.html").write_text(package_page.text, encoding="utf-8")

    metadata = {
        "collection": "CPTAC-COAD",
        "collection_page": TCIA_CPTAC_COAD_PAGE,
        "aspera_package_url": aspera_url,
        "note": (
            "TCIA exposes the public pathology package through IBM Aspera. "
            "The package URL and collection page were saved locally. "
            "Actual bulk transfer depends on Aspera tooling on this machine."
        ),
    }
    (tcia_dir / "download_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _write_readme(root: Path, tcga_stats: dict[str, Any], cptac_stats: dict[str, Any], tcia_stats: dict[str, Any]) -> None:
    readme = f"""# Public CRC dataset bundle

Created in: {root}

## Included

- `tcga/raw_gdc_download/`
  Optional existing local TCGA GDC download linked into the public data root.
- `tcga/downloads/rna_star_counts/`
  Public TCGA-COAD/READ STAR-count RNA files downloaded from GDC.
- `tcga/downloads/masked_somatic_mutation/`
  Public TCGA-COAD/READ masked somatic mutation MAF files downloaded from GDC.
- `tcga/metadata/`
  Clinical case table, cohort summary, and local manifest CSV files.
- `cptac/omics_raw_package/`
  CPTAC colon public package files downloaded through the `cptac` client.
- `cptac/omics_tables/`
  Parsed clinical, transcriptomics, proteomics, phosphoproteomics, mutation, and miRNA tables exported as TSV.
- `cptac/tcia_cptac_coad/`
  TCIA CPTAC-COAD collection page, public Aspera package URL, and metadata.

## Download status

- TCGA RNA files: {tcga_stats.get("rna_files", 0)} total, {tcga_stats.get("rna_failed", 0)} failed
- TCGA MAF files: {tcga_stats.get("maf_files", 0)} total, {tcga_stats.get("maf_failed", 0)} failed
- CPTAC omics tables exported: {", ".join(cptac_stats.get("tables_exported", []))}
- TCIA CPTAC-COAD package URL saved: {"yes" if tcia_stats.get("aspera_package_url") else "no"}

## Sources

- GDC: https://gdc.cancer.gov/access-data/gdc-data-portal
- PDC/CPTAC: https://proteomics.cancer.gov/data-portal
- TCIA CPTAC-COAD: https://www.cancerimagingarchive.net/collection/cptac-coad/
"""
    (root / "README_public_crc_datasets.md").write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    root = _ensure_dir(Path(args.root).expanduser().resolve())
    tcga_root = _ensure_dir(root / "tcga")
    cptac_root = _ensure_dir(root / "cptac")

    if TCGA_EXISTING_RAW.exists():
        _create_junction(tcga_root / "raw_gdc_download", TCGA_EXISTING_RAW)

    tcga_stats = _download_tcga_public_data(tcga_root, max_workers=max(1, args.max_workers))
    cptac_stats = _download_cptac_omics(cptac_root)
    tcia_stats = _save_tcia_cptac_coad_metadata(cptac_root)
    _write_readme(root, tcga_stats, cptac_stats, tcia_stats)

    print(json.dumps({"root": str(root), "tcga": tcga_stats, "cptac": cptac_stats, "tcia": tcia_stats}, indent=2))


if __name__ == "__main__":
    main()


