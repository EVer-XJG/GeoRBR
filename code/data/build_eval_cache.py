"""Build fixed evaluation instances.

A deterministic seed list is generated once for each dataset split:
transformed image pairs, homographies, dense displacement fields and valid
masks are cached and reused by every method (supplementary material).

Usage:
    python -m data.build_eval_cache --pairs <pairs.txt> --src-mod optical \\
        --tgt-mod sar --out <cache_dir> [--ood]
"""

import argparse
import os

import numpy as np
from tqdm import tqdm

from georbr.config import GeoRBRConfig
from data.perturbation import sample_perturbation, warp_target_by_flow
from data.dataset import _load_image

try:
    import cv2  # optional: faster resizing
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


def resize(a: np.ndarray, size=(512, 512)):
    """Bilinear resize of a float [0,1] image (cv2 preferred, PIL fallback)."""
    if _HAS_CV2:
        return cv2.resize(a, size, interpolation=cv2.INTER_LINEAR)
    from PIL import Image
    if a.ndim == 2:
        a2 = a[..., None]
    else:
        a2 = a
    img = Image.fromarray((np.clip(a2, 0, 1) * 255.0).astype(np.uint8))
    img = img.resize(size[::-1], Image.BILINEAR)
    out = np.array(img, dtype=np.float32) / 255.0
    return out[..., 0] if a.ndim == 2 else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="file with 'src tgt' lines")
    ap.add_argument("--src-mod", required=True)
    ap.add_argument("--tgt-mod", required=True)
    ap.add_argument("--out", required=True, help="cache dir for npz files")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--ood", action="store_true")
    ap.add_argument("--seed-base", type=int, default=0)
    args = ap.parse_args()

    cfg = GeoRBRConfig()
    os.makedirs(args.out, exist_ok=True)
    with open(args.pairs) as f:
        pairs = [line.split()[:2] for line in f if line.strip()]

    for i, (sp, tp) in enumerate(tqdm(pairs, desc="building eval cache")):
        s = _load_image(sp)
        t = _load_image(tp)
        s = resize(s, (args.size, args.size))
        t = resize(t, (args.size, args.size))
        flow, valid, _ = sample_perturbation(
            cfg, args.size, args.size, seed=args.seed_base + i, ood=args.ood)
        t_warped = warp_target_by_flow(torch_from(t, True), flow)[0]
        np.savez_compressed(
            os.path.join(args.out, f"{i:06d}.npz"),
            src=s.astype(np.float16),
            tgt=t_warped.cpu().numpy().transpose(1, 2, 0).astype(np.float16),
            flow=flow[0].cpu().numpy().astype(np.float16),
            valid=valid[0].cpu().numpy(),
        )
    print(f"cached {len(pairs)} instances in {args.out}")


def torch_from(a: np.ndarray, add_batch: bool = False):
    import torch
    if a.ndim == 2:
        a = a[..., None]
    x = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))
    return x.unsqueeze(0) if add_batch else x


if __name__ == "__main__":
    main()
