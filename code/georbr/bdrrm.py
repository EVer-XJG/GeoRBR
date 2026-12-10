"""Bridge-Discrepancy Recurrent Refinement Module (BDRRM).

Starting from the HBCM initialization F0, BDRRM iteratively corrects the
displacement field. At iteration k the current displacement is used to
retrieve local correlations and to warp the target bridge representations
into the source coordinate system (Eq. 11). The bridge discrepancy encodes
signed difference, absolute difference and multiplicative agreement
(Eq. 12); multi-scale cues are aggregated into a motion representation
(Eq. 13) and fed to a ConvGRU (Eq. 14).

    h_{k+1} = ConvGRU( h_k, M_k ),   dF_k = H_flow(h_{k+1}),  F_{k+1} = F_k + dF_k

The GRU operates at pyramid level 1 (1/4 resolution); the flow delta is
resized (with magnitude scaling, Eq. 4) to full resolution before
accumulation.

NOTE: correlation lookup uses a single batched grid_sample per level and
detached sampling positions (gradients flow through the feature values).
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GeoRBRConfig
from .hbcm import coords_grid, local_correlation
from .warp import resize_flow, warp_backward


class ConvGRU(nn.Module):
    def __init__(self, hidden: int, input_dim: int):
        super().__init__()
        self.convz = nn.Conv2d(hidden + input_dim, hidden, 3, padding=1)
        self.convr = nn.Conv2d(hidden + input_dim, hidden, 3, padding=1)
        self.convq = nn.Conv2d(hidden + input_dim, hidden, 3, padding=1)

    def forward(self, h: torch.Tensor, x: torch.Tensor):
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz(hx))
        r = torch.sigmoid(self.convr(hx))
        q = torch.tanh(self.convq(torch.cat([r * h, x], dim=1)))
        return (1 - z) * h + z * q


class MotionEncoder(nn.Module):
    """Aggregates flow, per-level correlation lookups and discrepancies."""

    def __init__(self, cfg: GeoRBRConfig):
        super().__init__()
        L = cfg.num_levels
        nd = (2 * cfg.lookup_radius + 1) ** 2
        self.corr_convs = nn.ModuleList([nn.Conv2d(nd, 64, 1) for _ in range(L)])
        self.disc_convs = nn.ModuleList(
            [nn.Conv2d(3 * cfg.fpn_channels, 128, 1) for _ in range(L)])
        in_ch = 2 + 64 * L + 128 * L
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.GELU(),
        )
        # plain flow-delta head (Eq. 14): H_flow outputs dF directly
        self.flow_head = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1), nn.GELU(),
            nn.Conv2d(128, 2, 3, padding=1),
        )
        nn.init.zeros_(self.flow_head[2].bias)

    def forward(self, flow_g: torch.Tensor, corr_g: List[torch.Tensor],
                disc_g: List[torch.Tensor]):
        feats = [flow_g]
        for c, cv in zip(corr_g, self.corr_convs):
            feats.append(cv(c))
        for d, dv in zip(disc_g, self.disc_convs):
            feats.append(dv(d))
        x = self.net(torch.cat(feats, dim=1))
        df = self.flow_head(x)
        return x, df


class BDRRM(nn.Module):
    def __init__(self, cfg: GeoRBRConfig):
        super().__init__()
        self.cfg = cfg
        self.K = cfg.recurrent_updates
        self.r = cfg.lookup_radius
        self.gru_level = cfg.gru_res_level  # 2 -> 1/8
        self.gru_size = cfg.gru_size
        self.sizes = cfg.feature_sizes
        self.h0_conv = nn.Conv2d(cfg.fpn_channels, cfg.gru_hidden, 3, padding=1)
        self.motion = MotionEncoder(cfg)
        self.gru = ConvGRU(cfg.gru_hidden, cfg.gru_hidden)

    def _build_volume(self, bs_l: torch.Tensor, bt_l: torch.Tensor):
        """Per-level correlation volume C_l(x, x+delta), delta in N_r.

        The volume depends only on the bridge features, so it is built once
        per forward pass; each iteration then *looks up* values around
        x + F_k(x) (Eq. 11: Q_k^l = Lookup(C_l, Resize_l(F_k))).
        """
        B, C, H, W = bs_l.shape
        pos = coords_grid(B, H, W, bs_l.device)
        return local_correlation(bs_l, bt_l, pos, self.r,
                                 center=self.cfg.center_corr)

    def _build_volumes(self, bs: List[torch.Tensor], bt: List[torch.Tensor]):
        return [self._build_volume(bs[l], bt[l]) for l in range(self.cfg.num_levels)]

    def _lookup(self, vol: torch.Tensor, flow_l: torch.Tensor):
        """Retrieve correlations around x + flow_l(x) from a prebuilt volume.

        vol: (B, Nd, H, W); flow_l: (B, 2, H, W). Returns (B, Nd, H, W).
        """
        B, Nd, H, W = vol.shape
        pos = coords_grid(B, H, W, vol.device) + flow_l.permute(0, 2, 3, 1)
        pos = pos.detach()
        gx_n = 2.0 * (pos[..., 0] + 0.5) / max(W - 1, 1) - 1.0
        gy_n = 2.0 * (pos[..., 1] + 0.5) / max(H - 1, 1) - 1.0
        grid = torch.stack([gx_n, gy_n], dim=-1)
        if grid.dtype != vol.dtype:
            grid = grid.to(vol.dtype)
        return F.grid_sample(vol, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=False)

    def _discrepancy(self, bs: torch.Tensor, bt: torch.Tensor, flow_l: torch.Tensor):
        """Eq. 12: signed diff, absolute diff, multiplicative agreement."""
        bt_w = warp_backward(bt, flow_l)
        return torch.cat([bs - bt_w, (bs - bt_w).abs(), bs * bt_w], dim=1)

    def _iteration(self, bs, bt, vols, f, h):
        """One recurrent update (checkpointed). bs/bt: lists of feature maps."""
        Hg, Wg = self.gru_size
        corr_g, disc_g = [], []
        for l in range(self.cfg.num_levels):
            Hl, Wl = self.sizes[l]
            f_l = resize_flow(f, (Hl, Wl))
            corr = self._lookup(vols[l], f_l)
            disc = self._discrepancy(bs[l], bt[l], f_l)
            corr_g.append(F.interpolate(corr, size=(Hg, Wg),
                                        mode="bilinear", align_corners=False))
            disc_g.append(F.interpolate(disc, size=(Hg, Wg),
                                        mode="bilinear", align_corners=False))
        f_g = resize_flow(f, (Hg, Wg))
        m, df_g = self.motion(f_g, corr_g, disc_g)
        h = self.gru(h, m)
        # GRU-level delta -> full resolution (magnitudes scaled, Eq. 4)
        df = resize_flow(df_g, (self.cfg.img_size, self.cfg.img_size))
        return h, df

    def forward(self, bs: List[torch.Tensor], bt: List[torch.Tensor],
                f0: torch.Tensor):
        """Returns (flows, h_final): flows[k] for k=1..K at full resolution."""
        Hg, Wg = self.gru_size
        h = F.interpolate(bs[self.gru_level - 1], size=(Hg, Wg),
                          mode="bilinear", align_corners=False)
        h = torch.tanh(self.h0_conv(h))
        # build per-level correlation volumes once (checkpointed)
        vols = torch.utils.checkpoint.checkpoint(
            self._build_volumes, bs, bt, use_reentrant=False)
        f = f0
        flows = []
        for k in range(self.K):
            h, df = torch.utils.checkpoint.checkpoint(
                self._iteration, bs, bt, vols, f, h, use_reentrant=False)
            f = f + df
            flows.append(f)
        return flows
