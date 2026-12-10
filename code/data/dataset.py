"""GeoRBR datasets.

Protocol summary (supplementary material):
  * identical 512x512 inputs, perturbations, valid masks and test instances
    across all methods
  * training: paired random cropping + horizontal/vertical flipping precede
    geometric perturbation; perturbations are sampled online
  * validation/test: fixed evaluation instances (cached transformed pairs,
    homographies, dense displacement fields and valid masks)
  * modality-specific photometric augmentations do not alter ground-truth
    geometry

Each dataset is described by:
  * a list of (source_path, target_path) pairs per split
  * the two modalities involved (order matters: source modality, target modality)
"""

import glob
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from georbr.config import GeoRBRConfig

from .perturbation import sample_perturbation, warp_target_by_flow
from .preprocessing import native_input, preprocess_image, prior_input

IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")


def _load_image(path: str) -> np.ndarray:
    """Load an image as float32 in [0, 1] (H, W, C) with C in {1, 3}.

    Falls back to OpenCV for GeoTIFFs PIL cannot decode. 16-bit integer
    images are scaled by 65535 (or 255 when the data range is 8-bit).
    """
    try:
        img = Image.open(path)
        img.load()
        if img.mode in ("I;16", "I;16L", "I;16B", "I"):
            arr = np.array(img, dtype=np.float32)
            arr = arr / 65535.0 if arr.max() > 255.0 else arr / 255.0
        elif img.mode == "F":
            arr = np.array(img, dtype=np.float32)
        else:
            img = img.convert("L") if img.mode == "L" else img.convert("RGB")
            arr = np.array(img, dtype=np.float32) / 255.0
    except Exception:
        import cv2
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise RuntimeError(f"cannot load image: {path}")
        if arr.dtype == np.uint16:
            arr = arr.astype(np.float32) / (65535.0 if arr.max() > 255 else 255.0)
        elif arr.dtype != np.float32:
            arr = arr.astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    return arr


class PairRegistry:
    """Registry of modality pairs and their split files (populated by the
    dataset preparation step; see data/README.md)."""

    DATASETS = {}  # name -> dict(source_modality, target_modality, split files)

    @classmethod
    def register(cls, name, src_mod, tgt_mod, train=None, val=None, test=None):
        cls.DATASETS[name] = {
            "src_mod": src_mod, "tgt_mod": tgt_mod,
            "train": train, "val": val, "test": test,
        }


class GeoRBRDataset(Dataset):
    """Training dataset with online perturbations.

    `pairs`: list of (src_path, tgt_path). At training time the pair is
    jointly cropped to 512x512 (upscaled if smaller), flipped, photometrically
    augmented, and geometrically perturbed.
    """

    def __init__(self, cfg: GeoRBRConfig, pairs: List[Tuple[str, str]],
                 src_mod: str, tgt_mod: str, train: bool = True,
                 ood: bool = False):
        self.cfg = cfg
        self.pairs = pairs
        self.src_mod = src_mod
        self.tgt_mod = tgt_mod
        self.train = train
        self.ood = ood
        self.img_size = cfg.img_size

    def __len__(self):
        return len(self.pairs)

    # ------------------------------------------------------------------
    # geometry / photometry
    # ------------------------------------------------------------------
    def _joint_crop(self, s: np.ndarray, t: np.ndarray):
        """Paired transform to 512x512 preserving spatial correspondence.

        If both images share the same native size >= 512, a paired random
        crop is taken (DroneVehicle). Otherwise BOTH images are resized to
        512x512 (PIE 256->512 upscale; DEM-OPT 640/256 -> 512), so the pair
        stays aligned either way.
        """
        Hs, Ws = s.shape[:2]
        Ht, Wt = t.shape[:2]
        if (Hs, Ws) == (Ht, Wt) and Hs >= self.img_size and Ws >= self.img_size:
            y0 = np.random.randint(0, Hs - self.img_size + 1)
            x0 = np.random.randint(0, Ws - self.img_size + 1)
            return (s[y0:y0 + self.img_size, x0:x0 + self.img_size],
                    t[y0:y0 + self.img_size, x0:x0 + self.img_size])
        return (self._resize(s, (self.img_size, self.img_size)),
                self._resize(t, (self.img_size, self.img_size)))

    @staticmethod
    def _resize(a: np.ndarray, size):
        """Bilinear resize PRESERVING the value range (float32).

        Matches the cv2-based resize used by the eval-cache builder; unlike a
        [0,1]-clamping path it also handles raw DEM elevations (thousands of
        meters). Returns (H, W, C).
        """
        if a.ndim == 2:
            a = a[..., None]
        H, W = size
        out = np.empty((H, W, a.shape[-1]), dtype=np.float32)
        try:
            import cv2
            for c in range(a.shape[-1]):
                out[..., c] = cv2.resize(a[..., c], (W, H),
                                         interpolation=cv2.INTER_LINEAR)
        except ImportError:
            for c in range(a.shape[-1]):
                img = Image.fromarray(a[..., c].astype(np.float32)).convert("F")
                out[..., c] = np.array(img.resize((W, H), Image.BILINEAR))
        return out

    def _flip(self, s, t):
        if np.random.rand() < 0.5:
            s = s[:, ::-1]
            t = t[:, ::-1]
        if np.random.rand() < 0.5:
            s = s[::-1]
            t = t[::-1]
        return s, t

    def _photo_aug(self, x: np.ndarray, mod: str) -> np.ndarray:
        """Modality-specific photometric augmentation on [0,1] floats.

        Kept deliberately mild: strong photometric shifts pull the BatchNorm
        running statistics away from the clean evaluation distribution.
        """
        if not self.cfg.photo_aug:
            return x
        rng = np.random
        if mod in ("optical", "map"):
            x = x * rng.uniform(0.9, 1.1)              # brightness
            x = np.clip(x + rng.uniform(-0.05, 0.05), 0, 1)
            if rng.rand() < 0.5:
                x = np.power(np.clip(x, 0, 1), rng.uniform(0.9, 1.1))  # gamma
        elif mod == "infrared":
            x = x * rng.uniform(0.92, 1.08)
            if rng.rand() < 0.5:
                x = np.power(np.clip(x, 0, 1), rng.uniform(0.9, 1.1))
        elif mod == "sar":
            noise = np.random.gamma(shape=32, scale=1.0 / 32,
                                    size=x.shape).astype(np.float32)
            x = np.clip(x * noise, 0, 1)
        elif mod == "dem":
            x = x + rng.normal(0, 0.01, size=x.shape).astype(np.float32)
        return np.clip(x, 0, 1)

    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        sp, tp = self.pairs[idx]
        s = _load_image(sp)
        t = _load_image(tp)
        if self.train:
            s, t = self._joint_crop(s, t)
            s, t = self._flip(s, t)
        else:
            s = self._resize(s, (self.img_size, self.img_size))
            t = self._resize(t, (self.img_size, self.img_size))

        # photometric augmentation on raw modality values (train only)
        if self.train:
            s = self._photo_aug(s, self.src_mod)
            t = self._photo_aug(t, self.tgt_mod)

        # geometric perturbation: keep source fixed, transform the target
        flow, valid, _ = sample_perturbation(
            self.cfg, self.img_size, self.img_size,
            seed=None if self.train else idx, ood=self.ood)

        # Warp the RAW target once, then apply the per-image modality
        # preprocessing (paper: "The transformed target is sampled once to
        # avoid repeated interpolation" + preprocessing "applied
        # independently to each image"). This matches the fixed eval
        # protocol, where cached transformed pairs are preprocessed at load.
        t_raw = torch.from_numpy(np.ascontiguousarray(t.transpose(2, 0, 1)))
        t_raw_warped = warp_target_by_flow(t_raw.unsqueeze(0), flow)[0]
        t_warped_np = t_raw_warped.cpu().numpy().transpose(1, 2, 0)
        s_pp = preprocess_image(s, self.src_mod)
        t_pp = preprocess_image(t_warped_np, self.tgt_mod)
        s_t = native_input(s_pp)
        t_t = native_input(t_pp)

        out = {
            "img_s": s_t, "img_t": t_t,
            "prior_s": prior_input(s_pp, self.src_mod),
            "prior_t": prior_input(t_pp, self.tgt_mod),
            "flow": flow[0], "valid": valid[0],
        }
        return out


class CachedEvalDataset(Dataset):
    """Evaluation dataset over fixed cached instances.

    Cache npz per pair: src (H, W, C_native float16 raw resized 512),
    tgt_warped (raw transformed target, float16), flow (2, H, W float16),
    valid (H, W bool).
    """

    def __init__(self, cfg: GeoRBRConfig, cache_dir: str,
                 src_mod: str, tgt_mod: str):
        self.cfg = cfg
        self.src_mod = src_mod
        self.tgt_mod = tgt_mod
        self.files = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d = np.load(self.files[idx])
        s = d["src"].astype(np.float32)
        t = d["tgt"].astype(np.float32)
        flow = torch.from_numpy(d["flow"].astype(np.float32))
        valid = torch.from_numpy(d["valid"].astype(bool))
        s_pp = preprocess_image(s, self.src_mod)
        t_pp = preprocess_image(t, self.tgt_mod)
        return {
            "img_s": native_input(s_pp),
            "img_t": native_input(t_pp),
            "prior_s": prior_input(s_pp, self.src_mod),
            "prior_t": prior_input(t_pp, self.tgt_mod),
            "flow": flow, "valid": valid,
        }
