"""Geometric perturbation and dense ground-truth generation
(supplementary material, "Geometric Perturbation and Ground-Truth
Generation").

For each initially aligned pair (Is, It) we keep the source fixed and
transform the target with the composed homography

    H = H_persp * H_aff * H_sim

where H_sim contains translation, rotation and isotropic scaling, H_aff
contains shear, and H_persp contains projective corner displacement. All
transformations are defined around the image center. Perspective offsets
are fractions of image width/height.

For a source pixel x = (x, y, 1)^T:

    xt = H^-1 x   (homogeneous),  x_t = (xt_x / xt_z, xt_y / xt_z)
    F*(x) = x_t - (x, y)

A pixel is valid only when both the source location and the transformed
target coordinate lie inside the image domain.

Standard ranges: translation +/-64 px, rotation +/-15 deg, scale [0.85,
1.15], shear +/-0.10, perspective +/-0.04. Strong OOD ranges are also
provided (Table 2 of the supplement).
"""

import numpy as np
import torch
import torch.nn.functional as F

from georbr.config import GeoRBRConfig


def sample_homography(cfg: GeoRBRConfig, H: int, W: int, seed=None,
                      ood: bool = False) -> np.ndarray:
    """Sample H = H_persp @ H_aff @ H_sim around the image center.

    Returns a 3x3 numpy homography mapping target coordinates to source
    coordinates (i.e. source = H @ target).
    """
    rng = np.random.RandomState(seed)
    if ood:
        tx, ty = cfg.ood_translation, cfg.ood_translation
        rot = cfg.ood_rotation
        s_lo, s_hi = cfg.ood_scale
        sh = cfg.ood_shear
        pe = cfg.ood_perspective
    else:
        tx, ty = cfg.pert_translation, cfg.pert_translation
        rot = cfg.pert_rotation
        s_lo, s_hi = cfg.pert_scale
        sh = cfg.pert_shear
        pe = cfg.pert_perspective

    dx = rng.uniform(-tx, tx)
    dy = rng.uniform(-ty, ty)
    theta = np.deg2rad(rng.uniform(-rot, rot))
    s = rng.uniform(s_lo, s_hi)
    shx = rng.uniform(-sh, sh)
    shy = rng.uniform(-sh, sh)
    px = rng.uniform(-pe, pe)   # perspective offset as fraction of W
    py = rng.uniform(-pe, pe)   # perspective offset as fraction of H

    c, s_ = np.cos(theta), np.sin(theta)
    cx, cy = W / 2.0, H / 2.0

    # similarity around the center: T(cx,cy) @ R @ S @ T(-cx,-cy) @ T(dx,dy)
    h_sim = np.array([
        [s * c, -s * s_, cx + dx + s * (-c * cx + s_ * cy)],
        [s * s_, s * c, cy + dy + s * (-s_ * cx - c * cy)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    # shear around the center
    h_aff = np.array([
        [1.0, shx, -shx * cy],
        [shy, 1.0, -shy * cx],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    # perspective (projective params normalized by image size)
    h_persp = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [px / W, py / H, 1.0],
    ], dtype=np.float64)
    H = h_persp @ h_aff @ h_sim
    return H


def gt_flow_from_homography(H: np.ndarray, H_img: int, W_img: int,
                            device="cpu") -> "tuple":
    """Dense ground-truth displacement F*(x) = H^-1 x - x and valid mask."""
    gy, gx = np.meshgrid(np.arange(H_img), np.arange(W_img), indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], axis=0)  # (3, N)
    Hinv = np.linalg.inv(H)
    xt = Hinv @ pts
    xt = xt[:2] / np.clip(xt[2:3], 1e-6, None)
    flow = xt - pts[:2]
    xt_x, xt_y = xt[0], xt[1]
    valid = ((xt_x >= 0) & (xt_x < W_img) & (xt_y >= 0) & (xt_y < H_img))
    flow = flow.reshape(2, H_img, W_img)
    valid = valid.reshape(H_img, W_img)
    return (torch.from_numpy(flow.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(valid).unsqueeze(0))


def warp_target_by_flow(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Warp the target image by the dense displacement field (bilinear)."""
    B, C, H, W = img.shape
    gy, gx = torch.meshgrid(torch.arange(H, device=img.device),
                            torch.arange(W, device=img.device), indexing="ij")
    base = torch.stack([gx, gy], dim=-1).float().unsqueeze(0)
    grid = base + flow.permute(0, 2, 3, 1)
    gx_n = 2.0 * (grid[..., 0] + 0.5) / W - 1.0
    gy_n = 2.0 * (grid[..., 1] + 0.5) / H - 1.0
    return F.grid_sample(img, torch.stack([gx_n, gy_n], dim=-1),
                         mode="bilinear", padding_mode="zeros",
                         align_corners=False)


def sample_perturbation(cfg: GeoRBRConfig, H: int, W: int, seed=None,
                        ood: bool = False):
    """Sample a homography and return GT flow, valid mask and warped target.

    Returns (flow, valid, H) as tensors/np array. The caller warps images.
    """
    Hnp = sample_homography(cfg, H, W, seed=seed, ood=ood)
    flow, valid = gt_flow_from_homography(Hnp, H, W)
    return flow, valid, Hnp
