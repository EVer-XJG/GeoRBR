"""Flow resizing, warping and valid-mask utilities.

Follows the supplementary material, Eq. (4): when a full-resolution
displacement field F = (Fx, Fy) is resized to pyramid level l, both spatial
resolution and displacement magnitude are scaled:

    Resize_l(F) = ( W_l/W Interp_l(Fx), H_l/H Interp_l(Fy) )

Upsampling from level l+1 to l multiplies the components by W_l/W_{l+1} and
H_l/H_{l+1} respectively.
"""

import torch
import torch.nn.functional as F


def resize_flow(flow: torch.Tensor, size) -> torch.Tensor:
    """Resize flow from its current (B, 2, H, W) to `size` (H', W').

    Displacement magnitudes are scaled proportionally to the resolution.
    """
    B, _, H, W = flow.shape
    Ht, Wt = size if isinstance(size, (tuple, list)) else (size, size)
    fx = F.interpolate(flow[:, :1], size=(Ht, Wt), mode="bilinear", align_corners=False) * (Wt / W)
    fy = F.interpolate(flow[:, 1:], size=(Ht, Wt), mode="bilinear", align_corners=False) * (Ht / H)
    return torch.cat([fx, fy], dim=1)


def upsample_flow(flow: torch.Tensor, size, ratio=None) -> torch.Tensor:
    """Upsample flow from level l+1 to level l (resolution ratio r).

    If `ratio` is None it is inferred from the size change.
    """
    B, _, H, W = flow.shape
    Ht, Wt = size if isinstance(size, (tuple, list)) else (size, size)
    if ratio is None:
        ratio = (Wt / W, Ht / H)
    fx = F.interpolate(flow[:, :1], size=(Ht, Wt), mode="bilinear", align_corners=False) * ratio[0]
    fy = F.interpolate(flow[:, 1:], size=(Ht, Wt), mode="bilinear", align_corners=False) * ratio[1]
    return torch.cat([fx, fy], dim=1)


def warp_backward(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Differentiable backward warp: W(img, F)(x) = img(x + F(x)).

    `flow` has the same spatial resolution as `img` and is defined from
    source pixel x to its target location x + F(x). Bilinear interpolation
    at non-integer coordinates.
    """
    B, C, H, W = img.shape
    gy, gx = torch.meshgrid(
        torch.arange(H, device=img.device, dtype=img.dtype),
        torch.arange(W, device=img.device, dtype=img.dtype),
        indexing="ij",
    )
    base = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(B, 2, H, W)  # (B, 2, H, W)
    grid = base + flow
    # normalize to [-1, 1] for grid_sample (align_corners=False convention)
    grid_norm = torch.stack([
        2.0 * (grid[:, 0] + 0.5) / W - 1.0,
        2.0 * (grid[:, 1] + 0.5) / H - 1.0,
    ], dim=-1)
    return F.grid_sample(img, grid_norm, mode="bilinear", padding_mode="zeros", align_corners=False)


def valid_mask_from_flow(flow: torch.Tensor, img_size, margin: float = 0.0) -> torch.Tensor:
    """Pixels whose source location AND x + F(x) both lie inside the domain."""
    B, _, H, W = flow.shape
    gy, gx = torch.meshgrid(
        torch.arange(H, device=flow.device, dtype=flow.dtype),
        torch.arange(W, device=flow.device, dtype=flow.dtype),
        indexing="ij",
    )
    xt = gx.unsqueeze(0) + flow[:, 0]
    yt = gy.unsqueeze(0) + flow[:, 1]
    hw, hh = img_size[1] - margin, img_size[0] - margin
    ok = (xt >= margin) & (xt < hw) & (yt >= margin) & (yt < hh)
    return ok  # (B, H, W)
