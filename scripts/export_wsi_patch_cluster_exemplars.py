"""Export representative WSI patch crops for latent patch clusters."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.wsi_utils import _get_base_magnification, _open_slide_image, _read_patch


def _build_slide_index(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for pattern in ("*.svs", "*.tif", "*.tiff", "*.ndpi", "*.mrxs"):
        for path in root.rglob(pattern):
            index.setdefault(path.stem.upper(), path)
    return index


def _load_patch(
    slide_path: Path,
    x: int,
    y: int,
    patch_size: int,
    mag: float,
) -> Image.Image:
    slide_obj, backend = _open_slide_image(slide_path)
    base_mag = _get_base_magnification(slide_obj, backend, fallback_mag=mag)
    read_size = max(1, int(round(patch_size * base_mag / max(mag, 1e-6))))
    patch = _read_patch(slide_obj, backend, int(x), int(y), read_size, patch_size)
    return Image.fromarray(np.asarray(patch, dtype=np.uint8))


def _export_examples(
    examples_df: pd.DataFrame,
    slide_index: dict[str, Path],
    patch_size: int,
    mag: float,
    output_dir: Path,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for _, row in examples_df.iterrows():
        feature_path = Path(row["path_feature_path"])
        slide_stem = feature_path.stem.upper()
        slide_path = slide_index.get(slide_stem)
        save_name = f"cluster_{int(row['cluster'])}_sample_{row['sample_id']}_patch_{int(row['patch_index'])}.png"
        save_path = output_dir / save_name
        status = "ok"
        if slide_path is None:
            status = "missing_raw_slide"
        else:
            try:
                patch_image = _load_patch(
                    slide_path=slide_path,
                    x=int(row["coord_x"]),
                    y=int(row["coord_y"]),
                    patch_size=patch_size,
                    mag=mag,
                )
                patch_image.save(save_path)
            except Exception as exc:  # pragma: no cover - image backend dependent
                status = f"failed:{exc}"
        rows.append(
            {
                "cluster": int(row["cluster"]),
                "sample_id": row["sample_id"],
                "risk_group": row["risk_group"],
                "risk": float(row["risk"]),
                "attention_weight": float(row["attention_weight"]),
                "patch_index": int(row["patch_index"]),
                "coord_x": int(row["coord_x"]),
                "coord_y": int(row["coord_y"]),
                "raw_slide_path": str(slide_path) if slide_path is not None else "",
                "export_path": str(save_path) if status == "ok" else "",
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def _make_panel(export_df: pd.DataFrame, save_png: Path, save_pdf: Path) -> None:
    ok_df = export_df.loc[export_df["status"] == "ok"].copy()
    if ok_df.empty:
        return
    clusters = sorted(ok_df["cluster"].unique().tolist())
    per_cluster = int(ok_df.groupby("cluster").size().max())
    fig, axes = plt.subplots(len(clusters), per_cluster, figsize=(4.2 * per_cluster, 3.3 * len(clusters)), dpi=220)
    axes = np.atleast_2d(axes)

    for row_idx, cluster in enumerate(clusters):
        cluster_df = ok_df.loc[ok_df["cluster"] == cluster].sort_values("attention_weight", ascending=False).reset_index(drop=True)
        for col_idx in range(per_cluster):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx >= len(cluster_df):
                continue
            record = cluster_df.iloc[col_idx]
            image = Image.open(record["export_path"]).convert("RGB")
            ax.imshow(image)
            ax.set_title(
                f"C{cluster} | {record['risk_group']}\n"
                f"risk={record['risk']:.3f}, attn={record['attention_weight']:.4f}",
                fontsize=9,
            )
    fig.suptitle("Figure 10. Representative raw WSI patch crops for latent patch clusters", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(save_png, dpi=300, bbox_inches="tight")
    fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--examples_csv", type=str, default="manuscript/tables/table_wsi_patch_cluster_examples.csv")
    args = parser.parse_args()

    config = OmegaConf.load(PROJECT_ROOT / args.config)
    wsi_root = Path(str(config.data.wsi_dirs.tcga)).resolve()
    patch_size = int(config.data.wsi.patch_size)
    mag = float(config.data.wsi.magnification)

    examples_df = pd.read_csv(PROJECT_ROOT / args.examples_csv)
    slide_index = _build_slide_index(wsi_root)

    export_dir = PROJECT_ROOT / "manuscript" / "figures" / "wsi_patch_cluster_examples"
    export_df = _export_examples(
        examples_df=examples_df,
        slide_index=slide_index,
        patch_size=patch_size,
        mag=mag,
        output_dir=export_dir,
    )
    export_df.to_csv(export_dir / "export_manifest.csv", index=False)

    _make_panel(
        export_df=export_df,
        save_png=PROJECT_ROOT / "manuscript" / "figures" / "figure_10_wsi_patch_cluster_exemplars.png",
        save_pdf=PROJECT_ROOT / "manuscript" / "figures" / "figure_10_wsi_patch_cluster_exemplars.pdf",
    )

    print(export_df.to_string(index=False))


if __name__ == "__main__":
    main()

