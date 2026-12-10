"""Slot-Structured Regional Reconstruction Module (SSRM).

At each pyramid level we define overlapping regions (8x8 feature pixels,
stride 4), extract fixed-resolution regional features with RoIAlign, and
decompose each region into M latent slots via iterative Slot Attention
(Locatello et al. 2020). A shared spatial-broadcast decoder reconstructs
the regional feature map and assignment logits; the reconstructed regions
are folded back with uniform averaging (coverage-count normalized) and the
bridge representation combines original, reconstructed and residual cues:

    B^q_l = h_l( [Z^q_l; Zhat^q_l; |Z^q_l - Zhat^q_l|] )

The slot decoder and slot initializations are shared across regions at the
same level and between source/target branches.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from .config import GeoRBRConfig


# --------------------------------------------------------------------------
# Slot Attention
# --------------------------------------------------------------------------

class SlotAttention(nn.Module):
    """Locatello et al. (2020) slot attention with GRU recurrent updates.

    Attention is normalized over slots (dim=1) for each input token, so
    slots compete to explain each token. Learns slots through a small number
    of iterations (3 by default).
    """

    def __init__(self, num_slots: int, slot_dim: int, iters: int = 3,
                 eps: float = 1e-8):
        super().__init__()
        self.num_slots = num_slots
        self.iters = iters
        self.eps = eps
        self.norm_inputs = nn.LayerNorm(slot_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_mlp = nn.LayerNorm(slot_dim)
        self.to_q = nn.Linear(slot_dim, slot_dim)
        self.to_k = nn.Linear(slot_dim, slot_dim)
        self.to_v = nn.Linear(slot_dim, slot_dim)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, 2 * slot_dim),
            nn.ReLU(),
            nn.Linear(2 * slot_dim, slot_dim),
        )

    def forward(self, inputs: torch.Tensor, slots: torch.Tensor):
        """inputs: (B, N_tok, D), slots: (B, M, D). Returns (B, M, D)."""
        B = inputs.shape[0]
        inputs = self.norm_inputs(inputs)
        k = self.to_k(inputs)  # (B, N, D)
        v = self.to_v(inputs)
        for _ in range(self.iters):
            slots_prev = slots
            slots = self.norm_slots(slots)
            q = self.to_q(slots)
            dots = torch.einsum("bmd,bnd->bmn", q, k) / (slots.shape[-1] ** 0.5)
            attn = (dots - dots.max(dim=1, keepdim=True).values).softmax(dim=1)  # over slots
            attn = attn + self.eps
            attn = attn / attn.sum(dim=1, keepdim=True)  # renormalize over slots (per token)
            updates = torch.einsum("bmn,bnd->bmd", attn, v)
            slots = self.gru(updates.reshape(-1, slots.shape[-1]),
                             slots_prev.reshape(-1, slots.shape[-1]))
            slots = slots.reshape(B, -1, slots.shape[-1])
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots


# --------------------------------------------------------------------------
# Spatial-broadcast slot decoder
# --------------------------------------------------------------------------

class SlotDecoder(nn.Module):
    """Shared spatial-broadcast convolutional decoder.

    Broadcasts each slot over the 8x8 regional grid (with learned positional
    encoding), decodes with shared convs, and predicts per slot:
      * a reconstructed regional feature map (C_out)
      * an assignment-logit map (1 channel, softmax over slots at each pos)
    """

    def __init__(self, slot_dim: int, out_ch: int, grid: int, num_slots: int,
                 hid: int = 256):
        super().__init__()
        self.grid = grid
        self.out_ch = out_ch
        self.num_slots = num_slots
        self.pos_embed = nn.Parameter(torch.randn(1, slot_dim, grid, grid) * 0.02)
        self.net = nn.Sequential(
            nn.Conv2d(slot_dim, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hid, hid, 3, padding=1), nn.ReLU(),
        )
        self.feat_head = nn.Conv2d(hid, out_ch, 1)
        self.logit_head = nn.Conv2d(hid, 1, 1)  # per-slot mask logit

    def forward(self, slots: torch.Tensor):
        """slots: (B, M, D) -> feats (B, M, C, g, g), logits (B, M, g, g)."""
        B, M, _ = slots.shape
        g = self.grid
        broadcast = slots[:, :, :, None, None].expand(B, M, -1, g, g)
        broadcast = broadcast + self.pos_embed
        h = self.net(broadcast.reshape(B * M, -1, g, g))
        feats = self.feat_head(h).reshape(B, M, self.out_ch, g, g)
        logits = self.logit_head(h).reshape(B, M, g, g)
        return feats, logits


# --------------------------------------------------------------------------
# SSRM
# --------------------------------------------------------------------------

class SSRM(nn.Module):
    """Regional reconstruction over one pyramid level (shared across levels
    through separate parameter sets, see `SSRMStack`)."""

    def __init__(self, cfg: GeoRBRConfig):
        super().__init__()
        self.cfg = cfg
        self.region = cfg.region_size          # 8
        self.stride = cfg.region_stride        # 4
        self.grid = cfg.roi_out                # 8x8 RoIAlign output
        self.M = cfg.num_slots                 # 4
        self.slot_dim = cfg.slot_dim           # 128
        self.ch = cfg.fpn_channels             # 256
        self.tok_proj = nn.Linear(self.ch, cfg.slot_proj)
        # learned slot init, shared across regions at the same level
        self.slot_init = nn.Parameter(torch.randn(1, self.M, self.slot_dim) * 0.02)
        self.slot_attn = SlotAttention(self.M, cfg.slot_proj, iters=cfg.slot_iters)
        self.decoder = SlotDecoder(cfg.slot_proj, self.ch, self.grid, self.M)

    def _slots_and_decode(self, flat: torch.Tensor, slots: torch.Tensor):
        """Slot attention (3 iters) + incremental softmax-weighted decode.

        Accumulates numerator/denominator of the slot-softmax combination to
        avoid materializing (B*N, M, C, g, g). Returns (B*N, C, g, g).
        Runs in fp16 (checkpoint recomputes happen outside autocast).
        """
        if flat.dtype == torch.float32 and flat.is_cuda:
            flat, slots = flat.half(), slots.half()
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
            C, device = self.ch, flat.device
            BN = flat.shape[0]
            slots = self.slot_attn(flat, slots)  # (B*N, M, D)
            feats, logits = self.decoder(slots)  # (BN, M, C, g, g), (BN, M, g, g)
            alpha = logits.softmax(dim=1)  # over M slots per position
            rhat = (alpha.unsqueeze(2) * feats).sum(dim=1)  # (BN, C, g, g)
        return rhat

    def _region_boxes(self, H: int, W: int, device) -> torch.Tensor:
        """Overlapping 8x8 boxes with stride 4 over the feature map."""
        ys = list(range(0, H - self.region + 1, self.stride))
        xs = list(range(0, W - self.region + 1, self.stride))
        boxes = []
        for y in ys:
            for x in xs:
                boxes.append([x, y, x + self.region, y + self.region])
        if not boxes:
            return torch.zeros(0, 4, device=device)
        return torch.tensor(boxes, dtype=torch.float32, device=device)

    def forward(self, z: torch.Tensor, ret_loss: bool = True):
        """z: (B, C, H, W) conditioned feature map.

        Returns:
          zhat: (B, C, H, W) folded-back reconstruction
          rec_loss: scalar tensor (if ret_loss)
        """
        B, C, H, W = z.shape
        device = z.device
        boxes = self._region_boxes(H, W, device)
        if boxes.numel() == 0:
            # level smaller than the region size: fall back to identity
            zhat = z
            return zhat, (zhat * 0).sum() if ret_loss else None
        N = boxes.shape[0]
        idx = torch.arange(B, device=device)[:, None].repeat(1, N).reshape(-1, 1)
        rois = torch.cat([idx, boxes.repeat(B, 1)], dim=1)  # (B*N, 5)

        # ---- per-region tokens: (B, N, g*g, C) ----
        # roi_align returns batch-major: all N boxes of batch 0 first, etc.
        regions = roi_align(z, rois, output_size=self.grid,
                            spatial_scale=1.0, aligned=True)  # (B*N, C, g, g)
        regions = regions.reshape(B, N, C, self.grid * self.grid)
        regions = regions.permute(0, 1, 3, 2)
        if (regions.dtype == torch.float32 and torch.is_autocast_enabled()
                and regions.is_cuda):
            regions = regions.half()  # keep graph transients in fp16
        tokens = self.tok_proj(regions)  # (B, N, g*g, D)

        # ---- slot attention + decode, under gradient checkpointing ----
        # (Eq. 7): rhat = sum_m softmax_m(alpha^m) (.) rhat^m
        flat = tokens.reshape(B * N, self.grid * self.grid, -1)
        slots = self.slot_init.expand(B * N, -1, -1)
        rhat = torch.utils.checkpoint.checkpoint(
            self._slots_and_decode, flat, slots, use_reentrant=False)
        rhat = rhat.reshape(B, N, C, self.grid, self.grid)

        # ---- reconstruction loss on regional features (Eq. 17) ----
        # Paper form: 1/N_l sum_n rho(||Rhat^q_{l,n} - R^q_{l,n}||_2) per
        # level, summed over levels and branches. rho is the Charbonnier
        # penalty of the flattened region-vector difference.
        rec_loss = None
        if ret_loss:
            r_in = regions  # (B, N, g*g, C) the RoIAlign inputs
            r_hat_flat = rhat.reshape(B, N, C, self.grid * self.grid).permute(0, 1, 3, 2)
            diff = (r_hat_flat - r_in).flatten(2)  # (B, N, g*g*C)
            err = (diff.pow(2).sum(dim=-1) + 1e-3 ** 2).sqrt()  # (B, N)
            rec_loss = err.mean()  # 1/N_l over regions (batch-averaged)

        # ---- fold back with coverage-count normalized averaging ----
        # F.fold sums overlapping windows in the same row-major order as the
        # anchor enumeration above, so we can fold in one vectorized call.
        patches = rhat.reshape(B, N, C * self.grid * self.grid).permute(0, 2, 1)
        zhat = F.fold(patches, output_size=(H, W), kernel_size=self.region,
                      stride=self.stride)
        ones = torch.ones(B, self.grid * self.grid, N, device=device)
        count = F.fold(ones, output_size=(H, W), kernel_size=self.region,
                       stride=self.stride)
        zhat = zhat / count.clamp(min=1.0)
        return zhat, rec_loss


class SSRMStack(nn.Module):
    """One SSRM per pyramid level. Level 1 (finest) has the most regions;
    all levels share the same module design with separate parameters."""

    def __init__(self, cfg: GeoRBRConfig):
        super().__init__()
        self.cfg = cfg
        self.level_modules = nn.ModuleList([SSRM(cfg) for _ in range(cfg.num_levels)])

    def forward(self, feats: List[torch.Tensor], ret_loss: bool = True):
        """feats: list of (B, C, H_l, W_l) -> (zhats, rec_loss).

        Eq. 17 sums the per-level reconstruction terms over levels (no
        1/L averaging); the source/target branch terms are summed in
        `geo_rbr_losses`.
        """
        zhats, losses = [], []
        for mod, f in zip(self.level_modules, feats):
            zhat, loss = mod(f, ret_loss=ret_loss)
            zhats.append(zhat)
            if loss is not None:
                losses.append(loss)
        rec_loss = sum(losses) if losses else None
        return zhats, rec_loss


class BridgeProjection(nn.Module):
    """h_l: [Z; Zhat; |Z - Zhat|] (768) -> 256."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 1),
        )

    def forward(self, z: torch.Tensor, zhat: torch.Tensor):
        return self.net(torch.cat([z, zhat, (z - zhat).abs()], dim=1))


def charbonnier(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return (x.pow(2) + eps ** 2).sqrt()
