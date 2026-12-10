"""Frozen DINOv3 ViT-B/16 prior encoder and lightweight prior adapters.

The prior pathway feeds modality-normalized 3-channel inputs through a
frozen shared DINOv3 backbone. Intermediate features after transformer
blocks {3, 6, 9, 12} (1-based, i.e. 0-based [2, 5, 8, 11]) are projected
by lightweight adapters (1x1 conv, normalization, GELU) and resized to the
pyramid levels.

DINOv3 uses RoPE positional embeddings, so it accepts arbitrary input
resolutions (512x512 -> 32x32 patch grid) without interpolation. Token
layout: [CLS(1), storage tokens(4), patch tokens(N)].

The backbone is built with the official facebookresearch/dinov3 package
(dinov3/hub/backbones.py); its weights stay frozen.
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GeoRBRConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv3Backbone(nn.Module):
    """Wraps the official DINOv3 ViT and exposes block-wise token features."""

    def __init__(self, vit: nn.Module, img_size: int = 512):
        super().__init__()
        self.vit = vit
        self.embed_dim = vit.embed_dim
        self.patch_size = vit.patch_size
        self.img_size = img_size
        self.grid = img_size // vit.patch_size  # 32 for 512/16
        self.num_extra_tokens = 1 + getattr(vit, "n_storage_tokens", 0)

        for p in vit.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor, blocks: List[int]):
        """x: (B, 3, H, W) ImageNet-normalized.

        `blocks`: 1-based transformer block indices (paper: {3, 6, 9, 12}).
        Returns a list of token tensors (B, 1 + n_storage + N, D).
        """
        idx = [b - 1 for b in blocks]  # official API is 0-based
        return self.vit._get_intermediate_layers_not_chunked(x, n=idx)


class PriorAdapter(nn.Module):
    """1x1 conv (768->256), normalization, GELU (Table 3)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.norm = nn.LayerNorm(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor):
        x = self.conv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        return self.act(x)


class PriorEncoder(nn.Module):
    """Frozen DINOv3 + adapters -> per-level prior feature maps P^q_l.

    Blocks {3, 6, 9, 12} map to pyramid levels {1, 2, 3, 4} (the finest
    level receives the shallowest block). All weights except the adapters
    are frozen.
    """

    def __init__(self, cfg: GeoRBRConfig, vit: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.backbone = DINOv3Backbone(vit, img_size=cfg.img_size)
        self.blocks = cfg.prior_blocks
        self.adapters = nn.ModuleList([
            PriorAdapter(cfg.prior_embed_dim, cfg.fpn_channels)
            for _ in cfg.prior_blocks
        ])

    @torch.no_grad()
    def _tokens(self, img: torch.Tensor):
        return self.backbone(img, self.blocks)

    def _tokens_to_map(self, toks: torch.Tensor):
        """Tokens (B, 1+reg+N, D) -> feature map (B, D, 32, 32)."""
        B, _, D = toks.shape
        g = self.backbone.grid
        toks = toks[:, self.backbone.num_extra_tokens:]
        return toks.reshape(B, g, g, D).permute(0, 3, 1, 2).contiguous()

    def forward(self, img: torch.Tensor, sizes):
        """img: (B, 3, H, W) ImageNet-normalized.

        Returns list of prior maps (B, 256, H_l, W_l) aligned to `sizes`.
        """
        tok_list = self._tokens(img)
        outs = []
        for toks, adapter, (Hl, Wl) in zip(tok_list, self.adapters, sizes):
            m = self._tokens_to_map(toks)
            if (m.shape[-2], m.shape[-1]) != (Hl, Wl):
                m = F.interpolate(m, size=(Hl, Wl), mode="bilinear",
                                  align_corners=False)
            outs.append(adapter(m))
        return outs


def build_dinov3(cfg: GeoRBRConfig) -> nn.Module:
    """Build the frozen DINOv3 ViT-B/16 (official package + checkpoint)."""
    if not cfg.prior_ckpt:
        raise ValueError("cfg.prior_ckpt must point to the DINOv3 .pth")
    import os
    import sys
    dino_root = os.environ.get("DINO3_PATH",
                               os.path.abspath(os.path.join(
                                   os.path.dirname(__file__), "..", "..", "dinov3")))
    if dino_root not in sys.path:
        sys.path.insert(0, dino_root)
    from dinov3.hub.backbones import dinov3_vitb16
    vit = dinov3_vitb16(pretrained=False)
    state = torch.load(cfg.prior_ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = vit.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[prior] missing={len(missing)} unexpected={len(unexpected)}")
    vit.eval()
    return vit
