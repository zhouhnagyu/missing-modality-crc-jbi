"""Extract WSI patch features for all slides in a cohort.

Usage:
    python scripts/extract_wsi_features.py --config configs/default.yaml --cohort tcga
    python scripts/extract_wsi_features.py --config configs/default.yaml --cohort cptac
    python scripts/extract_wsi_features.py --config configs/default.yaml --cohort surgen
    python scripts/extract_wsi_features.py --config configs/default.yaml --cohort tcga --input-dir /path/to/tcga_wsi
"""
import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.wsi_utils import process_slide

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class FallbackPatchEncoder(nn.Module):
    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.feature_dim = output_dim
        self.input_size = 256
        generator = torch.Generator().manual_seed(42)
        projection = torch.randn(48, output_dim, generator=generator) / (48 ** 0.5)
        self.register_buffer("projection", projection)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, output_size=(4, 4)).flatten(1)
        return pooled @ self.projection


class CTransPathConvStem(nn.Module):
    """Patch embedding stem required by the public CTransPath timm checkpoint."""

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=768, norm_layer=None, **kwargs) -> None:
        super().__init__()
        try:
            from timm.layers.helpers import to_2tuple
        except Exception as exc:  # pragma: no cover - timm is expected for this encoder
            raise RuntimeError("timm is required for CTransPathConvStem") from exc

        if patch_size != 4:
            raise ValueError("CTransPath patch_size must be 4")
        if embed_dim % 8 != 0:
            raise ValueError("CTransPath embed_dim must be divisible by 8")

        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        stem = []
        input_dim = in_chans
        output_dim = embed_dim // 8
        for _ in range(2):
            stem.extend([
                nn.Conv2d(input_dim, output_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(output_dim),
                nn.ReLU(inplace=True),
            ])
            input_dim = output_dim
            output_dim *= 2
        stem.append(nn.Conv2d(input_dim, embed_dim, kernel_size=1))
        self.proj = nn.Sequential(*stem)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1)
        return self.norm(x)


def _try_load_timm_encoder(model_name: str) -> nn.Module | None:
    try:
        import timm
    except ImportError:
        return None

    try:
        return timm.create_model(model_name, pretrained=True, num_classes=0)
    except Exception:
        logger.warning("Unable to load pretrained timm model %s; falling back to deterministic encoder", model_name)
        return None


def _try_load_ctranspath_encoder() -> nn.Module | None:
    try:
        import timm
    except ImportError:
        return None
    try:
        return timm.create_model(
            "hf-hub:1aurent/swin_tiny_patch4_window7_224.CTransPath",
            embed_layer=CTransPathConvStem,
            pretrained=True,
            num_classes=0,
        )
    except Exception:
        logger.warning("Unable to load public CTransPath checkpoint", exc_info=True)
        return None


def _build_encoder(config) -> nn.Module:
    feature_dim = int(config.data.wsi.feature_dim)
    encoder_name = str(config.data.wsi.encoder).lower()

    if encoder_name in {"ctranspath", "ctranspath_hf"}:
        encoder = _try_load_ctranspath_encoder()
    elif encoder_name == "gigapath":
        encoder = _try_load_timm_encoder("hf-hub:prov-gigapath/prov-gigapath")
    elif encoder_name in {"uni2", "uni2_h"}:
        encoder = _try_load_timm_encoder("hf-hub:MahmoodLab/UNI2-h")
    elif encoder_name == "uni":
        encoder = _try_load_timm_encoder("vit_small_patch16_224")
    else:
        encoder = None

    if encoder is None:
        if encoder_name in {"ctranspath", "ctranspath_hf", "gigapath", "uni2", "uni2_h"}:
            raise RuntimeError(
                f"Requested WSI encoder '{encoder_name}' could not be loaded. "
                "For gated models, authenticate to Hugging Face first; for CTransPath, check network access."
            )
        logger.warning("Falling back to deterministic patch encoder because pretrained WSI encoder was unavailable")
        return FallbackPatchEncoder(feature_dim)

    output_dim = getattr(encoder, "num_features", None)
    if output_dim != feature_dim:
        encoder = nn.Sequential(encoder, nn.Linear(int(output_dim), feature_dim))
        encoder.feature_dim = feature_dim  # type: ignore[attr-defined]
        encoder.input_size = 224  # type: ignore[attr-defined]
    else:
        encoder.feature_dim = feature_dim  # type: ignore[attr-defined]
        encoder.input_size = 224  # type: ignore[attr-defined]
    return encoder


def _find_wsi_files(search_root: Path) -> list[Path]:
    patterns = ("*.svs", "*.ndpi", "*.tiff", "*.tif", "*.mrxs", "*.png", "*.jpg", "*.jpeg")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(search_root.rglob(pattern)))

    dcm_groups: dict[Path, Path] = {}
    for dcm_path in sorted(search_root.rglob("*.dcm")):
        dcm_groups.setdefault(dcm_path.parent.resolve(), dcm_path.resolve())

    files.extend(dcm_groups.values())
    return sorted({file.resolve() for file in files})


def _load_existing_manifest(manifest_path: Path) -> pd.DataFrame:
    if manifest_path.exists():
        try:
            manifest = pd.read_csv(manifest_path)
            if "sample_id" not in manifest.columns and "slide_id" in manifest.columns:
                manifest["sample_id"] = manifest["slide_id"].astype(str)
            return manifest
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=["slide_id", "sample_id", "num_patches", "feature_dim", "save_path"])
    return pd.DataFrame(columns=["slide_id", "sample_id", "num_patches", "feature_dim", "save_path"])


def _sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "slide"


def _extract_tcga_sample_id(slide_path: Path) -> str:
    match = re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", slide_path.name.upper())
    return match.group(1) if match else slide_path.stem


def _infer_identifiers(cohort: str, slide_path: Path, wsi_root: Path) -> tuple[str, str, str]:
    relative_parts = slide_path.relative_to(wsi_root).parts if slide_path.is_relative_to(wsi_root) else slide_path.parts
    if cohort == "tcga":
        sample_id = _extract_tcga_sample_id(slide_path)
        slide_id = slide_path.stem
        save_name = slide_id
        return sample_id, slide_id, _sanitize_name(save_name)
    if cohort == "cptac":
        sample_id = relative_parts[0] if relative_parts else slide_path.parent.parent.name
        slide_group = slide_path.parent.name
        slide_id = f"{sample_id}__{slide_group}"
        save_name = slide_id
        return sample_id, slide_id, _sanitize_name(save_name)
    sample_id = relative_parts[0] if relative_parts else slide_path.stem
    slide_id = slide_path.stem
    return sample_id, slide_id, _sanitize_name(f"{sample_id}__{slide_id}")


def _select_one_slide_per_sample(cohort: str, slide_paths: list[Path], wsi_root: Path) -> list[Path]:
    selected: dict[str, Path] = {}
    for slide_path in slide_paths:
        sample_id, _slide_id, _save_name = _infer_identifiers(cohort, slide_path, wsi_root)
        selected.setdefault(sample_id, slide_path)
    return list(selected.values())


def _resolve_wsi_root(config, project_root: Path, cohort: str, input_dir: str | None) -> Path:
    if input_dir:
        return Path(input_dir).expanduser().resolve()

    configured_wsi_root = getattr(getattr(config.data, "wsi_dirs", {}), cohort, None)
    if configured_wsi_root:
        return Path(str(configured_wsi_root)).expanduser().resolve()

    configured_root = getattr(getattr(config.data, "raw_dirs", {}), cohort, None)
    if configured_root:
        return Path(str(configured_root)).expanduser().resolve()

    cohort_dir = project_root / "data" / cohort
    wsi_dir = cohort_dir / "wsi"
    if wsi_dir.exists():
        return wsi_dir.resolve()
    return cohort_dir.resolve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--cohort", type=str, required=True, choices=["tcga", "cptac", "surgen"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-slides", type=int, default=None, help="Optional limit for smoke tests or chunked extraction.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip slides that already have saved feature files.")
    parser.add_argument("--all-slides", action="store_true", help="Process every slide instead of the default one representative slide per sample.")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Optional external directory containing raw WSI files. If omitted, uses config.data.raw_dirs.<cohort> or data/<cohort>/wsi.",
    )
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    project_root = Path(args.config).resolve().parent.parent
    cohort_dir = project_root / "data" / args.cohort
    wsi_root = _resolve_wsi_root(config, project_root, args.cohort, args.input_dir)
    processed_dir = project_root / Path(str(config.data.processed_dir)) / args.cohort
    save_dir = processed_dir / "wsi_features"
    save_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / "wsi_manifest.csv"

    encoder = _build_encoder(config)
    slide_paths = _find_wsi_files(wsi_root)
    if not slide_paths:
        logger.warning("No WSI files found under %s", wsi_root)
        pd.DataFrame(columns=["slide_id", "num_patches", "feature_dim", "save_path"]).to_csv(manifest_path, index=False)
        return

    if not args.all_slides:
        slide_paths = _select_one_slide_per_sample(args.cohort, slide_paths, wsi_root)

    if args.max_slides is not None:
        slide_paths = slide_paths[: max(0, int(args.max_slides))]

    existing_manifest = _load_existing_manifest(manifest_path)
    existing_save_paths = set(Path(path).name for path in existing_manifest["save_path"].astype(str)) if ("save_path" in existing_manifest.columns and not existing_manifest.empty) else set()

    logger.info("Found %d WSI files under %s", len(slide_paths), wsi_root)

    manifest_rows: list[dict] = existing_manifest.to_dict(orient="records") if not existing_manifest.empty else []
    for slide_path in slide_paths:
        sample_id, slide_id, save_name = _infer_identifiers(args.cohort, slide_path, wsi_root)
        expected_name = f"{save_name}.pt"
        if args.skip_existing and expected_name in existing_save_paths and (save_dir / expected_name).exists():
            logger.info("Skipping %s because features already exist", slide_id)
            continue
        try:
            metadata = process_slide(
                slide_path,
                encoder=encoder,
                save_dir=save_dir,
                device=args.device,
                slide_id=slide_id,
                sample_id=sample_id,
                save_name=save_name,
            )
            manifest_rows.append(metadata)
            pd.DataFrame(manifest_rows).drop_duplicates(subset="slide_id", keep="last").to_csv(manifest_path, index=False)
            logger.info("Processed %s (%d patches)", metadata["slide_id"], metadata["num_patches"])
        except Exception as exc:
            logger.warning("Failed to process %s: %s", slide_path, exc)

    manifest = pd.DataFrame(manifest_rows).drop_duplicates(subset="slide_id", keep="last")
    manifest.to_csv(manifest_path, index=False)
    logger.info("Saved WSI manifest to %s", manifest_path)


if __name__ == "__main__":
    main()

