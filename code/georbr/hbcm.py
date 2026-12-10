"""Hierarchical Bridge Correlation Module (HBCM).

Coarse-to-fine initialization of the displacement field on the bridge
representations. At the coarsest level (l = L) HBCM performs global
all-pairs cosine correlation (Eq. 9) with softmax regression of the
expected target position. At finer levels it evaluates local correlations
around the upsampled estimate (Eq. 10):

    C_loc_l(x, delta) = C_l( x, x + up(F_{l+1})(x) + delta ),  delta in N_eta_l

with correlation radii {4, 4, 3, 3} across the pyramid, yielding the initial
full-resolution displacement field F0.

NOTE: sampling positions are detached from the autograd graph; gradients
flow through the sampled feature values (this avoids materializing the
per-delta sampling graph, which is prohibitively memory-heavy).
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GeoRBRConfig
from .warp import upsample_flow


def normalize_features(feat: torch.Tensor) -> torch.Tensor:
    # eps guards flat regions (e.g. electronic maps) whose feature vectors
    # can have (near-)zero norm, which would produce NaN correlations
    return F.normalize(feat, p=2, dim=1, eps=1e-6)


def coords_grid(B: int, H: int, W: int, device) -> torch.Tensor:
    gy, gx = torch.meshgrid(torch.arange(H, device=device),
                            torch.arange(W, device=device), indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).float()  # (H, W, 2)
    return grid.unsqueeze(0).expand(B, H, W, 2)


def local_correlation(bs: torch.Tensor, bt: torch.Tensor, pos: torch.Tensor,
                      radius: int, center: bool = True,
                      fp32_norm: bool = False) -> torch.Tensor:
    """Cosine similarity volume over a local window around `pos`.

    bs, bt: (B, C, H, W); pos: (B, H, W, 2) target sampling positions.
    Returns (B, Nd, H, W) with Nd = (2r+1)^2 in row-major delta order.

    `center` subtracts the per-image spatial mean before normalization so a
    dominant DC component does not make the cosine ~1 everywhere (see
    config.center_corr).

    `fp32_norm` runs only the L2 normalization in fp32 (F.normalize with
    eps=1e-6 is unsafe in fp16: the eps is below fp16 resolution, a
    tiny-norm vector divides by zero and the backward 1/norm^2 term
    explodes into NaN); the normalized features are cast back so the
    correlation itself keeps the fp16 memory footprint.
    """
    B, C, H, W = bs.shape
    device = bs.device
    # cast fp32 inputs down to fp16 for the volume (checkpoint recomputes
    # run outside the autocast context) — unless fp32 normalization is on
    if not fp32_norm and bs.dtype == torch.float32 and bs.is_cuda:
        bs, bt = bs.half(), bt.half()
    offsets = torch.arange(-radius, radius + 1, device=device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    deltas = torch.stack([dx, dy], dim=-1).float().reshape(-1, 2)  # (Nd, 2)
    Nd = deltas.shape[0]

    pos = pos.detach()  # no grad through sampling positions
    if center:
        bs = bs - bs.mean(dim=(2, 3), keepdim=True)
        bt = bt - bt.mean(dim=(2, 3), keepdim=True)
    if fp32_norm and bs.dtype != torch.float32:
        # normalize in fp32 (safe backward), then back to the volume dtype
        bs_n = F.normalize(bs.float(), p=2, dim=1, eps=1e-6).to(bs.dtype)
    else:
        bs_n = F.normalize(bs, p=2, dim=1, eps=1e-6)  # (B, C, H, W)
    # chunk over deltas to bound the (B, C, chunk, H, W) transient activation
    chunk = max(Nd // 9, 1)
    out = torch.empty(B, Nd, H, W, device=bs.device, dtype=bt.dtype)
    for i in range(0, Nd, chunk):
        n = min(chunk, Nd - i)
        pos_all = pos.unsqueeze(3) + deltas[i:i + n].view(1, 1, 1, n, 2)
        pos_all = pos_all.reshape(B, H * W * n, 2)
        gx_n = 2.0 * (pos_all[..., 0] + 0.5) / W - 1.0
        gy_n = 2.0 * (pos_all[..., 1] + 0.5) / H - 1.0
        grid = torch.stack([gx_n, gy_n], dim=-1).reshape(B, H * W * n, 1, 2)
        if grid.dtype != bt.dtype:
            grid = grid.to(bt.dtype)
        sample = F.grid_sample(bt, grid, mode="bilinear", padding_mode="zeros",
                               align_corners=False)  # (B, C, H*W*n, 1)
        sample = sample.reshape(B, C, n, H, W)
        out[:, i:i + n] = (bs_n.unsqueeze(2) * sample).sum(dim=1)
    return torch.nan_to_num(out, nan=0.0)  # (B, Nd, H, W)


class HBCM(nn.Module):
    def __init__(self, cfg: GeoRBRConfig):
        super().__init__()
        self.cfg = cfg
        self.radii = cfg.hbcm_radii  # per level 1..L
        self.sizes = cfg.feature_sizes

    def _global_corr_flow(self, bs: torch.Tensor, bt: torch.Tensor):
        """Global all-pairs correlation at the coarsest level (Eq. 9).

        Plain cosine-correlation softmax regression (Eq. 9): no
        temperature or learnable sharpness (paper-faithful).
        """
        B, C, H, W = bs.shape
        if self.cfg.center_corr:
            bs = bs - bs.mean(dim=(2, 3), keepdim=True)
            bt = bt - bt.mean(dim=(2, 3), keepdim=True)
        bs_f = normalize_features(bs).reshape(B, C, H * W)
        bt_f = normalize_features(bt).reshape(B, C, H * W)
        corr = torch.einsum("bcn,bcm->bnm", bs_f, bt_f)  # (B, N, M)
        corr = corr.softmax(dim=-1)
        grid_t = coords_grid(B, H, W, bs.device).reshape(B, H * W, 2)
        exp = torch.einsum("bnm,bmd->bnd", corr, grid_t)  # (B, N, 2)
        flow = (exp - grid_t).reshape(B, H, W, 2)
        return flow

    def forward(self, bs: List[torch.Tensor], bt: List[torch.Tensor]):
        """bs/bt: bridge feature lists, finest (l=1) -> coarsest (l=L).

        Returns F0: (B, 2, H, W) at full resolution.
        """
        L = len(bs)
        flow = self._global_corr_flow(bs[-1], bt[-1])  # (B, H_L, W_L, 2)
        for l in range(L - 2, -1, -1):  # from coarsest-1 down to finest
            Hl, Wl = self.sizes[l]
            flow = upsample_flow(flow.permute(0, 3, 1, 2), size=(Hl, Wl))
            flow = flow.permute(0, 2, 3, 1)
            pos = coords_grid(bs[l].shape[0], Hl, Wl, bs[l].device) + flow
            corr = torch.utils.checkpoint.checkpoint(
                local_correlation, bs[l], bt[l], pos, self.radii[l],
                self.cfg.center_corr, use_reentrant=False)
            prob = corr.softmax(dim=1)  # (B, Nd, H, W) plain softmax (Eq. 10)
            offsets = torch.arange(-self.radii[l], self.radii[l] + 1,
                                   device=bs[l].device)
            dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
            deltas = torch.stack([dx, dy], dim=-1).float().reshape(-1, 2)
            delta_exp = torch.einsum("bnhw,nd->bhwd", prob.float(), deltas)
            flow = flow + delta_exp
        H, W = self.cfg.img_size, self.cfg.img_size
        flow = upsample_flow(flow.permute(0, 3, 1, 2), size=(H, W))
        return flow  # (B, 2, H, W)
