"""Modality-specific preprocessing (supplementary material, "Modality-Specific
Preprocessing").

Frozen prior pathway (3-channel, ImageNet-normalized):
  * optical and map images retain three channels
  * single-channel infrared, SAR, DEM inputs are modality-normalized and
    replicated to three channels
  * infrared: clipped to the 1st-99th percentiles and rescaled to [0, 1]
  * SAR: log(1 + x) compression, percentile clipping, rescaling to [0, 1]
  * DEM: invalid pixels filled with nearest valid neighbors; elevations
    percentile-clipped and normalized to [0, 1]
  * optical / symbolic map: rescaled to [0, 1] without histogram matching

These operations are applied independently to each image. The trainable
localization encoder keeps each modality's native channel format.
"""

import numpy as np
import torch
import torch.nn.functional as F

from georbr.prior import IMAGENET_MEAN, IMAGENET_STD

MODALITIES = ("optical", "infrared", "sar", "map", "dem")


def to_float01(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32)
    if x.max() > 1.5:
        # assume 8-bit unless the range clearly exceeds it
        x = x / (65535.0 if x.max() > 255.0 else 255.0)
    return x


def percentile_clip01(x: np.ndarray, lo: float = 1.0, hi: float = 99.0,
                      per_image: bool = True) -> np.ndarray:
    """Clip to [lo, hi] percentiles and rescale to [0, 1] (per image)."""
    if per_image:
        lo_v, hi_v = np.percentile(x, (lo, hi))
        x = np.clip(x, lo_v, hi_v)
    else:
        lo_v, hi_v = x.min(), x.max()
    eps = np.float32(1e-8)
    x = (x - x.min()) / (x.max() - x.min() + eps)
    return x.astype(np.float32)


def nearest_valid_fill(x: np.ndarray) -> np.ndarray:
    """Fill invalid (NaN/inf) DEM pixels with nearest valid neighbors."""
    if not np.isnan(x).any() and not np.isinf(x).any():
        return x
    valid = np.isfinite(x)
    if not valid.any():
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    # propagate: fill NaN with the nearest valid value along rows then cols
    filled = np.where(valid, x, np.nan)
    idx = np.arange(x.shape[1])
    for _ in range(4):  # a few passes suffice for typical holes
        fwd = np.where(np.isfinite(filled), filled,
                       np.roll(filled, 1, axis=1))
        bwd = np.where(np.isfinite(filled), filled,
                       np.roll(filled, -1, axis=1))
        filled = np.where(np.isfinite(filled), filled, fwd)
        filled = np.where(np.isfinite(filled), filled, bwd)
        filled = np.where(np.isfinite(filled), filled,
                          np.roll(filled, 1, axis=0))
        filled = np.where(np.isfinite(filled), filled,
                          np.roll(filled, -1, axis=0))
    # any remaining: take the median of valid values
    remaining = ~np.isfinite(filled)
    if remaining.any():
        filled[remaining] = np.median(x[valid])
    return filled


def preprocess_image(img: np.ndarray, modality: str, for_prior: bool = True):
    """Per-image modality preprocessing.

    Returns a float32 array in [0, 1], shape (H, W, C_native).
    """
    img = img.squeeze()
    if img.ndim == 2:
        img = img[..., None]
    if modality in ("optical", "map"):
        x = to_float01(img)
    elif modality == "infrared":
        x = to_float01(img)
        x = percentile_clip01(x, 1.0, 99.0)
    elif modality == "sar":
        x = to_float01(img)
        x = np.log1p(x)
        x = percentile_clip01(x, 1.0, 99.0)
    elif modality == "dem":
        x = img.astype(np.float32)
        x = nearest_valid_fill(x)
        x = percentile_clip01(x, 1.0, 99.0)
    else:
        raise ValueError(f"unknown modality: {modality}")
    return x


def prior_input(img01: np.ndarray, modality: str) -> torch.Tensor:
    """Convert a preprocessed [0,1] image to the 3-channel, ImageNet-
    normalized prior-pathway tensor."""
    if img01.shape[-1] == 1:
        img01 = np.repeat(img01, 3, axis=-1)
    assert img01.shape[-1] == 3
    x = torch.from_numpy(np.ascontiguousarray(img01.transpose(2, 0, 1)))
    mean = x.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def native_input(img01: np.ndarray) -> torch.Tensor:
    """Native-channel tensor for the trainable encoder (C in {1, 3})."""
    return torch.from_numpy(np.ascontiguousarray(img01.transpose(2, 0, 1)))
