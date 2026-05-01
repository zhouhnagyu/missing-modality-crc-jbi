"""Process one SurGen case in an isolated subprocess.

The official SurGen ZIP can contain partially corrupted Zarr stores after an
interrupted download. Some corrupted stores can crash the Python process when
their chunks are accessed. Running one case per subprocess lets the parent
workflow continue even if a single case segfaults.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_surgen import _load_zarr_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--store", action="append", default=[])
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_blocks: list[np.ndarray] = []
    coord_blocks: list[np.ndarray] = []
    slide_names: list[str] = []
    patch_counts: list[int] = []
    unreadable_rows: list[dict[str, str]] = []

    for store_path in args.store:
        zarr_dir = Path(store_path)
        try:
            features, coords = _load_zarr_payload(zarr_dir)
        except Exception as exc:
            unreadable_rows.append({"zarr_store": str(zarr_dir), "error": repr(exc)})
            continue
        feature_blocks.append(features)
        if coords is not None:
            coord_blocks.append(np.asarray(coords))
        slide_names.append(zarr_dir.stem)
        patch_counts.append(int(features.shape[0]))

    if not feature_blocks:
        print(json.dumps({
            "status": "skipped",
            "sample_id": args.case_id,
            "unreadable_store_count": len(unreadable_rows),
            "unreadable_rows": unreadable_rows,
        }))
        return

    case_features = np.concatenate(feature_blocks, axis=0) if len(feature_blocks) > 1 else feature_blocks[0]
    coords_tensor = None
    if coord_blocks and len(coord_blocks) == len(feature_blocks):
        case_coords = np.concatenate(coord_blocks, axis=0) if len(coord_blocks) > 1 else coord_blocks[0]
        coords_tensor = torch.as_tensor(case_coords)

    save_path = output_dir / f"{args.case_id}.pt"
    torch.save(
        {
            "features": torch.as_tensor(case_features, dtype=torch.float32),
            "coords": coords_tensor,
            "slide_ids": slide_names,
            "slide_patch_counts": torch.tensor(patch_counts, dtype=torch.long),
        },
        save_path,
    )
    print(json.dumps({
        "status": "success",
        "sample_id": args.case_id,
        "slide_count": len(slide_names),
        "slide_ids": slide_names,
        "n_patches": int(case_features.shape[0]),
        "feature_dim": int(case_features.shape[1]),
        "save_path": str(save_path),
        "unreadable_store_count": len(unreadable_rows),
        "unreadable_rows": unreadable_rows,
    }))


if __name__ == "__main__":
    main()

