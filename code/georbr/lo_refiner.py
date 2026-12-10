"""LoRetta-style multi-scale residual refiner (Stage II fine stage).

Adapted from LoRetta (TPAMI 2026, Apache 2.0): at each of three pyramid
levels (L3 -> L2 -> L1) a stack of residual conv blocks consumes

    [ ref features, warped sensed features, local correlation volume,
      residual embedding (current flow + matchability) ]

and predicts an additive flow delta plus a per-pixel matchability map.
Output heads are zero-initialized so refinement starts from the coarse
field (F0) and matchability starts at sigmoid(0) = 0.5.

Conventions: all flows are pixel units at their own resolution (512 for the
running field, level-resolved for per-level computation); cross-resolution
moves use georbr.warp.resize_flow / upsample_flow. The local correlation
reuses hbcm.local_correlation (chunked, fp16-safe, detached sampling
positions, spatial-mean centering per cfg.center_corr).
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GeoRBRConfig
from .hbcm import coords_grid, local_correlation
from .warp import resize_flow, upsample_flow, warp_backward


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, kernel_size: int, *,
                 bias: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size,
                               padding=kernel_size // 2, bias=bias)
        self.norm1 = nn.BatchNorm2d(out_dim, momentum=0.1)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_dim, out_dim, 1)
        self.skip = nn.Identity() if in_dim == out_dim else \
            nn.Conv2d(in_dim, out_dim, 1)

    def forward(self, features):
        residual = self.conv2(self.relu1(self.norm1(self.conv1(features))))
        return F.relu(residual + self.skip(features))


class RefinerLevel(nn.Module):
    """One pyramid level of the residual refiner."""

    def __init__(self, feat_dim: int, radius: int, hidden: int, blocks: int,
                 res_embed: int):
        super().__init__()
        self.radius = radius
        nd = (2 * radius + 1) ** 2
        # b_s, warped b_t, signed diff, abs diff, local correlation, residual
        # embedding (the signed-diff path is the one surviving signal in the
        # old BDRRM and de-DCs the features for free)
        in_dim = 4 * feat_dim + nd + res_embed
        self.residual_embedding = nn.Sequential(
            nn.Conv2d(3, res_embed, 1),
            nn.GELU(),
            nn.Conv2d(res_embed, res_embed, 1),
        )
        self.block1 = ResidualBlock(in_dim, hidden, 3, bias=True)
        self.hidden_blocks = nn.Sequential(
            *[ResidualBlock(hidden, hidden, 3, bias=False)
              for _ in range(blocks)]
        )
        self.flow_head = nn.Conv2d(hidden, 2, 1)
        self.match_head = nn.Conv2d(hidden, 1, 1)
        for head in (self.flow_head, self.match_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, b_s, b_t, f_l, m_l):
        """b_s/b_t: (B, C, H, W) bridge features; f_l: (B, 2, H, W) current
        flow at level resolution; m_l: (B, 1, H, W) matchability.

        Returns (dflow, match): additive flow delta (B, 2, H, W) and fresh
        matchability (B, 1, H, W) in [0, 1].
        """
        B, C, H, W = b_s.shape
        warped = warp_backward(b_t, f_l)                    # (B, C, H, W)
        diff = b_s - warped
        pos = coords_grid(B, H, W, b_s.device) + f_l.permute(0, 2, 3, 1)
        # fp32 normalization keeps the backward safe; the volume stays fp16
        corr = local_correlation(b_s, b_t, pos, self.radius,
                                 center=True, fp32_norm=True)  # (B, Nd, H, W)
        emb = self.residual_embedding(torch.cat([f_l, m_l], dim=1))
        x = torch.cat([b_s, warped, diff, diff.abs(), corr, emb], dim=1)
        h = self.hidden_blocks(self.block1(x)).float()
        dflow = self.flow_head(h)
        match = torch.sigmoid(self.match_head(h))
        return dflow, match


class LoRefiner(nn.Module):
    """Three-scale residual refinement of F0 on bridge features."""

    def __init__(self, cfg: GeoRBRConfig):
        super().__init__()
        self.cfg = cfg
        self.levels = list(cfg.lo_refine_levels)
        self.sizes = cfg.feature_sizes
        self.img_size = cfg.img_size
        self.refiners = nn.ModuleList([
            RefinerLevel(cfg.fpn_channels, r, cfg.lo_hidden, cfg.lo_blocks,
                         cfg.lo_res_embed)
            for r in cfg.lo_corr_radii
        ])

    def forward(self, bs: List[torch.Tensor], bt: List[torch.Tensor],
                f0: torch.Tensor, coarse_match: torch.Tensor):
        """bs/bt: bridge lists (finest -> coarsest); f0: (B, 2, 512, 512);
        coarse_match: (B, 1, H, W) at the locator level.

        Returns (flows, matches): flows is a list of the running field after
        each level's update (B, 2, 512, 512) each; matches holds the fresh
        matchability (B, 1, H_l, W_l) of each level.
        """
        f = f0
        m = F.interpolate(coarse_match, (self.img_size, self.img_size),
                          mode="nearest")
        flows, matches = [], []
        for li, refiner in zip(self.levels, self.refiners):
            size = self.sizes[li]
            f_l = resize_flow(f, size)
            m_l = F.interpolate(m, size=size, mode="nearest")
            dflow, m_new = refiner(bs[li], bt[li], f_l, m_l)
            f = f + upsample_flow(dflow, (self.img_size, self.img_size))
            m = F.interpolate(m_new, (self.img_size, self.img_size),
                              mode="nearest")
            flows.append(f)
            matches.append(m_new)
        return flows, matches
