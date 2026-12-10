"""Registration metrics (supplementary material, Eq. 6-8).

    e(x)    = ||F(x) - F*(x)||_2
    AEPE    = mean_{x in V} e(x)
    CMR@tau = |{x in V : e(x) < tau}| / |V| * 100%
"""

from typing import Dict

import torch


@torch.no_grad()
def compute_metrics(flow: torch.Tensor, flow_gt: torch.Tensor,
                    valid: torch.Tensor, thresholds=(1, 3, 5)) -> Dict[str, float]:
    """flow/flow_gt: (B, 2, H, W); valid: (B, H, W) bool."""
    epe = (flow - flow_gt).pow(2).sum(dim=1).sqrt()  # (B, H, W)
    valid = valid.bool()
    n = valid.sum().clamp(min=1)
    aepe = (epe * valid).sum() / n
    out = {"AEPE": aepe.item()}
    for t in thresholds:
        cmr = ((epe < t) & valid).sum() / n * 100.0
        out[f"CMR@{t}"] = cmr.item()
    return out


@torch.no_grad()
def accumulate_metrics(acc: Dict[str, float], cur: Dict[str, float],
                       count: int = 1) -> Dict[str, float]:
    if not acc:
        return {k: v * count for k, v in cur.items()}
    return {k: acc[k] + v * count for k, v in cur.items()}


@torch.no_grad()
def average_metrics(acc: Dict[str, float], n_imgs: int) -> Dict[str, float]:
    return {k: v / max(n_imgs, 1) for k, v in acc.items()}
