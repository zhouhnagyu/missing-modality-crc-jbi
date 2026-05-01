from pathlib import Path

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

try:
    import openslide  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    openslide = None

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover - optional dependency
    ndimage = None


logger = logging.getLogger(__name__)


def _open_slide_image(wsi_path: Path):
    if openslide is not None:
        try:
            slide = openslide.OpenSlide(str(wsi_path))
            return slide, "openslide"
        except Exception:
            logger.debug("Falling back to PIL for %s", wsi_path, exc_info=True)

    image = Image.open(wsi_path).convert("RGB")
    return image, "pil"


def _get_level_image(slide_obj, backend: str, level: int) -> Image.Image:
    if backend == "openslide":
        level = min(level, slide_obj.level_count - 1)
        dims = slide_obj.level_dimensions[level]
        return slide_obj.read_region((0, 0), level, dims).convert("RGB")

    image = slide_obj.copy()
    downsample = max(1, 2 ** max(level, 0))
    width = max(1, image.width // downsample)
    height = max(1, image.height // downsample)
    return image.resize((width, height), Image.Resampling.BILINEAR)


def _infer_feature_dim(encoder: nn.Module) -> int:
    for attr in ("out_dim", "feature_dim", "num_features", "embed_dim", "output_dim"):
        value = getattr(encoder, attr, None)
        if isinstance(value, int):
            return value
    return 0


def _resolve_encoder_output(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        tensor = output
    elif isinstance(output, dict):
        tensor = None
        for key in ("features", "embeddings", "last_hidden_state", "logits"):
            value = output.get(key)
            if isinstance(value, torch.Tensor):
                tensor = value
                break
        if tensor is None:
            tensor = next(value for value in output.values() if isinstance(value, torch.Tensor))
    elif isinstance(output, (list, tuple)):
        tensor = next(value for value in output if isinstance(value, torch.Tensor))
    else:
        raise TypeError(f"Unsupported encoder output type: {type(output)!r}")

    if tensor.ndim == 4:
        tensor = F.adaptive_avg_pool2d(tensor, output_size=1).flatten(1)
    elif tensor.ndim > 2:
        tensor = tensor.flatten(start_dim=1)
    return tensor


def _get_base_dimensions(slide_obj, backend: str) -> tuple[int, int]:
    if backend == "openslide":
        return slide_obj.dimensions
    return slide_obj.size


def _get_base_magnification(slide_obj, backend: str, fallback_mag: float) -> float:
    if backend != "openslide":
        return fallback_mag

    objective_power = slide_obj.properties.get(
        getattr(openslide, "PROPERTY_NAME_OBJECTIVE_POWER", "openslide.objective-power")
    )
    if objective_power is None:
        return fallback_mag
    try:
        return float(objective_power)
    except (TypeError, ValueError):
        return fallback_mag


def _infer_mask_scale(slide_obj, backend: str, tissue_mask: np.ndarray) -> tuple[float, float]:
    base_width, base_height = _get_base_dimensions(slide_obj, backend)
    mask_height, mask_width = tissue_mask.shape[:2]
    return mask_width / max(base_width, 1), mask_height / max(base_height, 1)


def _read_patch(slide_obj, backend: str, x: int, y: int, read_size: int, patch_size: int) -> np.ndarray:
    if backend == "openslide":
        patch = slide_obj.read_region((x, y), 0, (read_size, read_size)).convert("RGB")
    else:
        patch = slide_obj.crop((x, y, x + read_size, y + read_size)).convert("RGB")
    if patch.size != (patch_size, patch_size):
        patch = patch.resize((patch_size, patch_size), Image.Resampling.BILINEAR)
    return np.asarray(patch, dtype=np.uint8)


def detect_tissue(wsi_path: Path, level: int = 2) -> np.ndarray:
    """Detect tissue region in WSI via HSV saturation thresholding.

    Args:
        wsi_path: Path to whole-slide image file
        level: Pyramid level for tissue detection (lower res = faster)

    Returns:
        Binary tissue mask at given pyramid level
    """
    slide_obj, backend = _open_slide_image(wsi_path)
    level_image = _get_level_image(slide_obj, backend, level)
    hsv = np.asarray(level_image.convert("HSV"), dtype=np.uint8)
    saturation = hsv[..., 1].astype(np.float32)

    threshold = max(15.0, float(np.percentile(saturation, 60) * 0.5))
    tissue_mask = saturation > threshold

    if ndimage is not None:
        tissue_mask = ndimage.binary_opening(tissue_mask, structure=np.ones((3, 3), dtype=bool))
        tissue_mask = ndimage.binary_closing(tissue_mask, structure=np.ones((5, 5), dtype=bool))
        tissue_mask = ndimage.binary_fill_holes(tissue_mask)

    return tissue_mask.astype(np.uint8)


def extract_patches(
    wsi_path: Path,
    tissue_mask: np.ndarray,
    patch_size: int = 256,
    mag: float = 20.0,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Extract tissue patches at target magnification.

    Args:
        wsi_path: Path to WSI
        tissue_mask: Binary tissue mask from detect_tissue
        patch_size: Patch size in pixels at target magnification
        mag: Target magnification level

    Returns:
        (patches: list of (H,W,3) arrays, coords: (N,2) array of top-left coords)
    """
    slide_obj, backend = _open_slide_image(wsi_path)
    scale_x, scale_y = _infer_mask_scale(slide_obj, backend, tissue_mask)
    base_mag = _get_base_magnification(slide_obj, backend, fallback_mag=mag)
    read_size = max(1, int(round(patch_size * base_mag / max(mag, 1e-6))))
    base_width, base_height = _get_base_dimensions(slide_obj, backend)

    patches: list[np.ndarray] = []
    coords: list[tuple[int, int]] = []

    for y in range(0, max(base_height - read_size + 1, 1), read_size):
        for x in range(0, max(base_width - read_size + 1, 1), read_size):
            mask_x0 = min(int(x * scale_x), tissue_mask.shape[1])
            mask_y0 = min(int(y * scale_y), tissue_mask.shape[0])
            mask_x1 = min(int(np.ceil((x + read_size) * scale_x)), tissue_mask.shape[1])
            mask_y1 = min(int(np.ceil((y + read_size) * scale_y)), tissue_mask.shape[0])
            if mask_x1 <= mask_x0 or mask_y1 <= mask_y0:
                continue

            mask_region = tissue_mask[mask_y0:mask_y1, mask_x0:mask_x1]
            if float(mask_region.mean()) < 0.25:
                continue

            patch = _read_patch(slide_obj, backend, x, y, read_size, patch_size)
            white_fraction = np.mean(np.all(patch >= 220, axis=-1))
            if white_fraction > 0.7:
                continue

            patches.append(patch)
            coords.append((x, y))

    if not coords:
        return [], np.empty((0, 2), dtype=np.int64)

    return patches, np.asarray(coords, dtype=np.int64)


def encode_patches(
    patches: list[np.ndarray],
    encoder: nn.Module,
    device: str = "cuda",
    batch_size: int = 256,
) -> torch.Tensor:
    """Encode patches into feature vectors using pretrained encoder.

    Returns:
        (N, D) feature tensor
    """
    if not patches:
        feature_dim = _infer_feature_dim(encoder)
        return torch.empty((0, feature_dim), dtype=torch.float32)

    target_device = torch.device(device if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    encoder = encoder.to(target_device)
    encoder.eval()
    target_input_size = getattr(encoder, "input_size", None)

    features: list[torch.Tensor] = []
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            batch_arrays = np.stack(patches[start:start + batch_size], axis=0)
            batch = torch.from_numpy(batch_arrays).permute(0, 3, 1, 2).float() / 255.0
            if isinstance(target_input_size, int) and batch.shape[-1] != target_input_size:
                batch = F.interpolate(
                    batch,
                    size=(target_input_size, target_input_size),
                    mode="bilinear",
                    align_corners=False,
                )
            batch = (batch - mean) / std
            batch = batch.to(target_device)
            encoded = _resolve_encoder_output(encoder(batch))
            features.append(encoded.detach().cpu())

    return torch.cat(features, dim=0)


def process_slide(
    wsi_path: Path,
    encoder: nn.Module,
    save_dir: Path,
    device: str = "cuda",
    slide_id: str | None = None,
    sample_id: str | None = None,
    save_name: str | None = None,
) -> dict:
    """Full pipeline: detect tissue -> extract patches -> encode -> save.

    Returns:
        Metadata dict: {slide_id, num_patches, feature_dim, save_path}
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    slide_id = slide_id or wsi_path.stem
    save_name = save_name or slide_id
    tissue_mask = detect_tissue(wsi_path)
    patches, coords = extract_patches(wsi_path, tissue_mask)
    features = encode_patches(patches, encoder=encoder, device=device)

    save_path = save_dir / f"{save_name}.pt"
    payload = {
        "slide_id": slide_id,
        "sample_id": sample_id or slide_id,
        "features": features.cpu(),
        "coords": torch.as_tensor(coords, dtype=torch.long),
        "num_patches": int(features.shape[0]),
        "feature_dim": int(features.shape[1]) if features.ndim == 2 else 0,
    }
    torch.save(payload, save_path)

    return {
        "slide_id": slide_id,
        "sample_id": payload["sample_id"],
        "num_patches": payload["num_patches"],
        "feature_dim": payload["feature_dim"],
        "save_path": str(save_path),
    }

