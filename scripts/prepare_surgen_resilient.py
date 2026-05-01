"""Resilient SurGen preparation via one-case-per-subprocess isolation."""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_surgen import _discover_zarr_dirs, _task_metadata_from_repo, _write_labels

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _run_worker(case_id: str, stores: list[Path], output_dir: Path) -> tuple[int, dict | None, str]:
    worker = PROJECT_ROOT / "scripts" / "prepare_surgen_worker.py"
    command = [
        sys.executable,
        str(worker),
        "--case-id",
        case_id,
        "--output-dir",
        str(output_dir),
    ]
    for store in stores:
        command.extend(["--store", str(store)])

    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    payload = None
    stdout = result.stdout.strip()
    if stdout:
        last_line = stdout.splitlines()[-1]
        try:
            payload = json.loads(last_line)
        except json.JSONDecodeError:
            payload = None
    stderr = result.stderr.strip()
    return result.returncode, payload, stderr


def _build_manifest_from_results(results: list[dict], output_root: Path) -> pd.DataFrame:
    manifest = pd.DataFrame(results)
    if manifest.empty:
        raise RuntimeError("No SurGen cases were successfully converted.")
    manifest = manifest.sort_values("sample_id").reset_index(drop=True)
    manifest.to_csv(output_root / "wsi_manifest.csv", index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--extract-dir", type=str, default="/path/to/public_crc_datasets/surgen/emb")
    parser.add_argument("--repo-dir", type=str, default="/path/to/public_crc_datasets/surgen_repo")
    parser.add_argument("--processed-dir", type=str, default="/path/to/public_crc_datasets/surgen_processed")
    args = parser.parse_args()

    _ = OmegaConf.load(args.config)
    extract_dir = Path(args.extract_dir).resolve()
    repo_dir = Path(args.repo_dir).resolve()
    processed_dir = Path(args.processed_dir).resolve()
    wsi_dir = processed_dir / "wsi_features"
    wsi_dir.mkdir(parents=True, exist_ok=True)

    case_to_stores = _discover_zarr_dirs(extract_dir)
    success_rows: list[dict] = []
    unreadable_rows: list[dict] = []
    failed_cases: list[dict] = []

    cases = sorted(case_to_stores.items())
    total = len(cases)
    for idx, (case_id, stores) in enumerate(cases, start=1):
        if idx % 50 == 0 or idx == total:
            logger.info("Resilient SurGen conversion progress: %d / %d cases", idx, total)
        returncode, payload, stderr = _run_worker(case_id, stores, wsi_dir)
        if returncode != 0:
            failed_cases.append(
                {
                    "sample_id": case_id,
                    "returncode": returncode,
                    "stderr": stderr[:2000],
                }
            )
            continue
        if payload is None:
            failed_cases.append(
                {
                    "sample_id": case_id,
                    "returncode": returncode,
                    "stderr": stderr[:2000],
                }
            )
            continue
        unreadable_rows.extend(
            {
                "sample_id": payload["sample_id"],
                "zarr_store": row["zarr_store"],
                "error": row["error"],
            }
            for row in payload.get("unreadable_rows", [])
        )
        if payload.get("status") != "success":
            continue
        success_rows.append(
            {
                "sample_id": payload["sample_id"],
                "slide_count": payload["slide_count"],
                "slide_ids": ";".join(payload["slide_ids"]),
                "n_patches": payload["n_patches"],
                "feature_dim": payload["feature_dim"],
                "save_path": payload["save_path"],
            }
        )

    manifest = _build_manifest_from_results(success_rows, processed_dir)
    if unreadable_rows:
        pd.DataFrame(unreadable_rows).to_csv(processed_dir / "surgen_unreadable_stores.csv", index=False)
    if failed_cases:
        pd.DataFrame(failed_cases).to_csv(processed_dir / "surgen_failed_cases.csv", index=False)

    metadata = _task_metadata_from_repo(repo_dir, set(manifest["sample_id"]))
    metadata = metadata.merge(
        manifest[["sample_id", "slide_count", "n_patches", "feature_dim"]],
        on="sample_id",
        how="inner",
    )
    metadata.to_csv(processed_dir / "surgen_task_metadata.csv", index=False)
    _write_labels(metadata, processed_dir)

    summary = {
        "n_case_features": int(len(manifest)),
        "n_survival_5y": int((metadata["survival_5y"] != -1).sum()),
        "n_kras": int((metadata["kras"] != -1).sum()),
        "n_braf": int((metadata["braf"] != -1).sum()),
        "n_nras": int((metadata["nras"] != -1).sum()),
        "n_failed_cases": int(len(failed_cases)),
        "n_unreadable_stores": int(len(unreadable_rows)),
    }
    logger.info("Resilient SurGen preparation complete: %s", summary)


if __name__ == "__main__":
    main()

