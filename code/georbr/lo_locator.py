"""LoRetta-style affine locator (Stage II coarse-stage replacement).

Adapted from LoRetta (TPAMI 2026, Apache 2.0):
  1. A multi-view transformer contextualizes the bridge descriptors of both
     modalities (alternating global self/cross attention, 2D RoPE).
  2. A softmax matching embedding (with a learned no-match option) regresses
     the expected sensed position per reference pixel as a Fourier position
     embedding, which a small decoder turns into a coarse warp field plus a
     per-pixel matchability map (zero-initialized heads).
  3. A matchability-weighted affine fit regularizes the coarse field into a
     global prior F0 at full resolution.

Unlike HBCM's plain cosine correlation, the softmax matching here is directly
supervised by L_flow, which forces the bridge descriptors to become
discriminative (this is what breaks the DC-uniformity attractor diagnosed on
PIE, where the plain correlation path was blind to constant features).

Conventions: flows are pixel units at their own resolution; cross-resolution
moves use georbr.warp (resize_flow / upsample_flow); sampling coordinates use
the (pos + 0.5)/W align_corners=False convention of warp_backward.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GeoRBRConfig
from .hbcm import coords_grid
from .warp import upsample_flow


# --------------------------------------------------------------------------
# Rotary position embedding (2D token grid)
# --------------------------------------------------------------------------

def build_rope_2d(H: int, W: int, dim: int, device, dtype):
    """Rotary angles for a (H, W) token grid, row-major.

    Returns (sin, cos), each (1, 1, H*W, dim//2). The complex pair
    (x[..., i], x[..., i + dim//2]) rotates by the x-axis angle for
    i < dim//4 and by the y-axis angle otherwise.
    """
    n = dim // 2
    nx = n // 2
    freq = 1.0 / (10000.0 ** (torch.arange(0, nx, device=device,
                                           dtype=torch.float32) / nx))
    gy, gx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                            torch.arange(W, device=device, dtype=torch.float32),
                            indexing="ij")
    ang_x = gx.reshape(-1, 1) * freq[None]      # (H*W, nx)
    ang_y = gy.reshape(-1, 1) * freq[None]      # (H*W, nx)
    ang = torch.cat([ang_x, ang_y], dim=-1)     # (H*W, n)
    sin = ang.sin().to(dtype).view(1, 1, H * W, n)
    cos = ang.cos().to(dtype).view(1, 1, H * W, n)
    return sin, cos


def apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor):
    """x: (B, heads, tokens, dim); sin/cos: (1, 1, tokens, dim//2)."""
    n = x.shape[-1] // 2
    x1, x2 = x[..., :n], x[..., n:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# --------------------------------------------------------------------------
# Multi-view transformer
# --------------------------------------------------------------------------

class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, value, sin=None, cos=None):
        B, T, C = value.shape
        qkv = self.qkv(value).reshape(B, T, 3, self.num_heads,
                                      C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
        if sin is not None:
            q = apply_rope(q, sin, cos)
            k = apply_rope(k, sin, cos)
        # Manual softmax attention: SDPA's flash backend hangs intermittently
        # on this driver/torch-2.3 combo (observed: random steps spin forever
        # at 100% GPU with the main thread in R state). torch's softmax
        # kernel upcasts internally and subtracts the row max, so fp16
        # logits are safe (exp() stays bounded); materializing an fp32
        # (B, heads, 2048, 2048) attention map here instead costs ~1GB and
        # OOMs the 46GB card (pie_lo11's launch crash).
        scale = 1.0 / (C // self.num_heads) ** 0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        attended = attn @ v
        attended = attended.transpose(1, 2).reshape(B, T, C)
        return self.proj(attended)


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = SelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, value, sin=None, cos=None):
        value = value + self.attn(self.norm1(value), sin=sin, cos=cos)
        return value + self.mlp(self.norm2(value))


class MultiViewTransformer(nn.Module):
    """Alternating global (both views, no RoPE) / per-view (RoPE) attention.

    descriptors: (B, V, H, W, D) -> (B, V, H, W, out_dim). Mirrors LoRetta's
    layout: even blocks attend over the stacked two-view token sequence,
    odd blocks attend within each view with 2D positional encoding.
    """

    def __init__(self, in_dim: int, out_dim: int, dim: int, depth: int,
                 heads: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.projector = nn.Linear(in_dim, dim)
        self.output_projector = nn.Linear(dim, out_dim)
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, descriptors):
        B, V, H, W, _ = descriptors.shape
        tokens = self.projector(descriptors.flatten(1, -2))  # (B, V*H*W, dim)
        sin, cos = build_rope_2d(H, W, self.dim // self.heads,
                                 tokens.device, tokens.dtype)
        for index, block in enumerate(self.blocks):
            if index % 2 == 1:
                t = tokens.view(B, V, H * W, self.dim).transpose(1, 2)
                t = t.reshape(B * V, H * W, self.dim)
                t = block(t, sin=sin, cos=cos)
                t = t.view(B, V, H * W, self.dim).transpose(1, 2)
                tokens = t.reshape(B, V * H * W, self.dim)
            else:
                tokens = block(tokens)
        out = self.output_projector(self.norm(tokens))
        return out.view(B, V, H, W, -1)


# --------------------------------------------------------------------------
# Match embedding
# --------------------------------------------------------------------------

class MatchEmbedding(nn.Module):
    """Softmax matching -> expected sensed Fourier position embedding.

    reference/sensed descriptors: (B, H, W, D). Returns (B, H, W, pos_dim).
    """

    def __init__(self, dim: int, pos_dim: int, temperature: float):
        super().__init__()
        self.temperature = temperature
        # fixed random Fourier frequencies (as in LoRetta)
        self.register_buffer("pos_freq",
                             2 * math.pi * torch.randn(pos_dim // 2, 2))
        self.no_match_embedding = nn.Parameter(torch.zeros(pos_dim))
        self.no_match_logit = nn.Parameter(torch.tensor(0.0))

    def _pos_emb(self, H: int, W: int, device, dtype):
        """Fourier features of normalized [-1, 1] pixel coordinates."""
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=device,
                           dtype=torch.float32),
            torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=device,
                           dtype=torch.float32),
            indexing="ij")
        pos = torch.stack([gx, gy], dim=-1).reshape(-1, 2)  # (N, 2)
        proj = pos @ self.pos_freq.to(device).T                # (N, pos_dim//2)
        return torch.cat([proj.sin(), proj.cos()], dim=-1).to(dtype)

    def forward(self, ref_desc, sen_desc):
        B, HR, WR, D = ref_desc.shape
        HS, WS = sen_desc.shape[1:3]
        # normalize in fp32: eps=1e-6 is meaningless in fp16 and a tiny-norm
        # vector divides by zero there (backward 1/norm^2 explodes)
        ref = F.normalize(ref_desc.float(), p=2, dim=-1, eps=1e-6)
        sen = F.normalize(sen_desc.float(), p=2, dim=-1, eps=1e-6)
        ref = ref.to(ref_desc.dtype)
        sen = sen.to(sen_desc.dtype)
        sim = torch.einsum("bhwd,bijd->bhwij", ref, sen)
        logits = (sim / self.temperature).reshape(B, HR * WR, HS * WS)
        logits = torch.cat(
            [logits,
             self.no_match_logit.expand(B, HR * WR, 1)], dim=2)
        prob = logits.softmax(dim=2)  # (B, NR, NS+1)

        pos_emb = self._pos_emb(HS, WS, ref_desc.device, ref_desc.dtype)
        cands = torch.cat(
            [pos_emb.reshape(1, HS * WS, -1).expand(B, -1, -1),
             self.no_match_embedding.to(ref_desc).reshape(1, 1, -1).expand(
                 B, 1, -1)], dim=1)
        match_emb = torch.einsum("bns,bsd->bnd", prob, cands)
        return match_emb.reshape(B, HR, WR, -1)


# --------------------------------------------------------------------------
# Affine fit
# --------------------------------------------------------------------------

def matchability_weighted_affine(coarse_warp, matchability):
    """Fit a 6-parameter affine map from the coarse correspondences.

    coarse_warp: (B, 2, H, W) pixel units; matchability: (B, 1, H, W) in
    [0, 1]. Returns A: (B, 2, 3) mapping reference pixel coords to sensed
    coords (at the coarse resolution), identity on ill-conditioned fits.
    """
    B, _, H, W = coarse_warp.shape
    device, dtype = coarse_warp.device, coarse_warp.dtype
    ref = coords_grid(B, H, W, device)                      # (B, H, W, 2)
    sensed = ref + coarse_warp.permute(0, 2, 3, 1)
    w = matchability[:, 0]                                  # (B, H, W)
    M = torch.cat([ref, torch.ones_like(ref[..., :1])], dim=-1)  # (B,H,W,3)
    wm = (w.unsqueeze(-1) * M).float()
    reg = 1e-4 * torch.eye(3, device=device).unsqueeze(0)
    MtWM = torch.einsum("bhwi,bhwj->bij", wm, M.float()) + reg  # (B,3,3)
    MtWY = torch.einsum("bhwi,bhwd->bid", wm, sensed.float())   # (B,3,2)
    try:
        A = torch.linalg.solve(MtWM, MtWY)                    # (B,3,2)
    except RuntimeError:
        A = torch.zeros(B, 3, 2, device=device)
        A[:, 0, 0] = 1.0
        A[:, 1, 1] = 1.0
    return A.permute(0, 2, 1).to(dtype)                       # (B,2,3)


def affine_field(A, img_size):
    """Dense flow of the affine map at `img_size` resolution, pixel units.

    A: (B, 2, 3) in coarse-resolution pixel coords. The linear part commutes
    with the uniform scale between the coarse grid and the image, so the
    same A applies directly at full resolution.
    """
    B = A.shape[0]
    H = W = img_size
    device, dtype = A.device, A.dtype
    gy, gx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                            torch.arange(W, device=device, dtype=torch.float32),
                            indexing="ij")
    x = torch.stack([gx, gy], dim=-1).reshape(1, -1, 2).expand(B, -1, -1)
    xy1 = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)  # (B, N, 3)
    mapped = torch.einsum("bij,bnj->bni", A, xy1.to(dtype))
    f = (mapped - x.to(dtype)).permute(0, 2, 1).reshape(B, 2, H, W)
    return f


# --------------------------------------------------------------------------
# LoLocator
# --------------------------------------------------------------------------

class LoLocator(nn.Module):
    """Coarse localization: bridge descriptors -> F0 + coarse matchability."""

    def __init__(self, cfg: GeoRBRConfig):
        super().__init__()
        self.cfg = cfg
        self.level = cfg.lo_level
        self.img_size = cfg.img_size
        dim = cfg.fpn_channels
        self.mvt = MultiViewTransformer(dim, cfg.lo_out_dim,
                                        cfg.lo_dim, cfg.lo_depth, cfg.lo_heads)
        self.match_embedding = MatchEmbedding(cfg.lo_out_dim, cfg.lo_pos_dim,
                                              cfg.lo_match_temp)
        self.decoder = nn.Sequential(
            nn.Conv2d(cfg.lo_pos_dim, cfg.lo_hidden, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cfg.lo_hidden, cfg.lo_hidden, 3, 1, 1),
            nn.ReLU(inplace=True),
        )
        # zero-initialized heads: coarse warp starts at zero, the affine fit
        # then starts at the identity and grows with supervision
        self.warp_head = nn.Conv2d(cfg.lo_hidden, 2, 3, 1, 1)
        self.match_head = nn.Conv2d(cfg.lo_hidden, 1, 3, 1, 1)
        for head in (self.warp_head, self.match_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, bs, bt):
        """bs/bt: bridge feature lists (finest -> coarsest).

        Returns (f0, coarse_warp, coarse_match):
            f0           (B, 2, 512, 512) affine field, pixel units
            coarse_warp  (B, 2, H_l, W_l) raw correspondence field
            coarse_match (B, 1, H_l, W_l) matchability in [0, 1]
        """
        Hl, Wl = self.cfg.feature_sizes[self.level]
        b_s, b_t = bs[self.level], bt[self.level]          # (B, 256, H, W)
        # stack to (B, V=2, C, H, W) then move features last for the MVT
        descriptors = torch.stack([b_s, b_t], dim=1).permute(0, 1, 3, 4, 2)
        contextualized = self.mvt(descriptors)             # (B, 2, H, W, D)
        ref_c, sen_c = contextualized[:, 0], contextualized[:, 1]
        match_emb = self.match_embedding(ref_c, sen_c)     # (B, H, W, pos_dim)
        dec = self.decoder(match_emb.permute(0, 3, 1, 2).contiguous().float())
        coarse_warp = self.warp_head(dec)                  # (B, 2, H, W)
        coarse_match = torch.sigmoid(self.match_head(dec))  # (B, 1, H, W)
        # F0 is the coarse field itself (upsampled to full resolution): the
        # rigid affine fit is dropped from the flow path. Diagnostics showed
        # the fitted field frozen at AEPE ~55.3 (useless) while the coarse
        # field itself learned to ~32 px under direct supervision — the
        # homography-family GT has non-affine components the fit cannot
        # represent, and the refiner must not start from a dead field.
        f0 = upsample_flow(coarse_warp, (self.img_size, self.img_size))
        return f0, coarse_warp, coarse_match
