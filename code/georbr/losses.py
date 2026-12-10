"""Training objectives (main paper Eqs. 15-20).

    rho(u) = sqrt(||u||_2^2 + eps^2)                     (Charbonnier)

    L_flow   = sum_k gamma^(K-k) * sum_x V(x) rho(F_k(x)-F*(x)) / (sum_x V(x) + eps)
    L_rec    = sum_{q,l} 1/N_l sum_n rho(Rhat^q_{l,n} - R^q_{l,n})
    L_bridge = sum_l sum_x V_l(x) rho(Bs_l(x) - W(Bt_l, F*_l)(x)) / (sum_x V_l(x) + eps)
    L_smooth = 1/|Omega| sum_x rho(grad_x F_K) + rho(grad_y F_K)

    L = L_flow + lr*L_rec + lb*L_bridge + ls*L_smooth
"""

from typing import List, Optional

import torch
import torch.nn.functional as F

from .config import GeoRBRConfig
from .hbcm import coords_grid
from .warp import resize_flow, warp_backward


def charbonnier(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return (x.pow(2) + eps ** 2).sqrt()


def flow_loss(flows: List[torch.Tensor], flow_gt: torch.Tensor,
              valid: torch.Tensor, gamma: float, eps: float = 1e-3):
    """Eq. 16 over the initial estimate (flows[0]) and all K refinements.

    Per-pixel penalty is the Charbonnier of the 2-vector endpoint error;
    the paper does NOT normalize by the sum of the gamma weights.
    """
    K = len(flows) - 1
    total = 0.0
    for k, f in enumerate(flows):
        w = gamma ** (K - k)
        err = ((f - flow_gt).pow(2).sum(dim=1) + eps ** 2).sqrt()
        num = (err * valid).sum() / (valid.sum() + eps)
        total = total + w * num
    return total


def bridge_loss(bs: List[torch.Tensor], bt: List[torch.Tensor],
                flow_gt: torch.Tensor, valid: torch.Tensor,
                eps: float = 1e-3):
    """Eq. 18: Charbonnier consistency of the RAW bridge features under
    ground-truth warping.

        L_bridge = sum_l sum_x V_l(x) rho(Bs_l(x) - W(Bt_l, F*_l)(x))
                            / (sum_x V_l(x) + eps)

    rho is the Charbonnier penalty over the channel vector. No contrastive
    terms and no loss balancing: the reconstruction loss anchors the slot
    decoder, so the consistency term cannot collapse on its own.
    """
    total = 0.0
    for b_s, b_t in zip(bs, bt):
        f_l = resize_flow(flow_gt, (b_s.shape[-2], b_s.shape[-1]))
        v_l = F.interpolate(valid[:, None].float(), size=b_s.shape[-2:],
                            mode="nearest")[:, 0] > 0.5
        b_t_w = warp_backward(b_t, f_l)
        err = ((b_s - b_t_w).pow(2).sum(dim=1) + eps ** 2).sqrt()
        total = total + (err * v_l).sum() / (v_l.sum() + eps)
    return total


def smooth_loss(flow: torch.Tensor, eps: float = 1e-3):
    """Eq. 19 on the final displacement field: Charbonnier of the 2-vector
    spatial gradients, averaged over all positions."""
    grad_x = flow[:, :, :, 1:] - flow[:, :, :, :-1]
    grad_y = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    rx = (grad_x.pow(2).sum(dim=1) + eps ** 2).sqrt()
    ry = (grad_y.pow(2).sum(dim=1) + eps ** 2).sqrt()
    return rx.mean() + ry.mean()


def nce_matching_loss(b_s: torch.Tensor, b_t: torch.Tensor,
                      flow_gt: torch.Tensor, valid: torch.Tensor,
                      radius: int = 4, temperature: float = 0.1,
                      eps: float = 1e-3):
    """Local NCE matching loss on the bridge features (paper Table 11).

    For every valid pixel the GT displacement is turned into a local
    softmax matching problem: the feature of the true correspondence must
    out-score the other candidates in a +-radius window. This directly
    trains the discriminative fingerprint that every variant so far lacks
    (top-1 ~0.1% vs the paper's 84.2%) — plain cosine, matching the
    diagnostic metric, so a uniform/DC feature cannot satisfy it.
    """
    from .hbcm import local_correlation

    B, C, H, W = b_s.shape
    f_l = resize_flow(flow_gt, (H, W))
    pos = coords_grid(B, H, W, b_s.device) + f_l.permute(0, 2, 3, 1)
    # fp32 normalization: the 1/norm^2 backward term explodes in fp16 once
    # the NCE loss sharpens features (this was pie_lo7/lo8's NaN source)
    corr = local_correlation(b_s, b_t, pos, radius, center=False,
                             fp32_norm=True)  # (B,Nd,H,W)
    logits = (corr / temperature).float()
    logits = logits - logits.amax(dim=1, keepdim=True).detach()  # fp32 stable
    prob = logits.softmax(dim=1)
    center = (logits.shape[1] - 1) // 2
    v = (F.interpolate(valid[:, None].float(), size=(H, W),
                       mode="nearest")[:, 0] > 0.5).float()
    nll = -(prob[:, center].clamp(min=1e-8).log())
    return (nll * v).sum() / (v.sum() + eps)


def coarse_warp_loss(coarse_warp: torch.Tensor, flow_gt: torch.Tensor,
                     valid: torch.Tensor, eps: float = 1e-3):
    """Direct pixel-wise Charbonnier AEPE of the locator's coarse warp.

    Without this term the coarse correspondence field only receives
    gradients through the 6-parameter affine fit (diluted by the 1024-point
    pseudo-inverse), so the softmax matching never learns which sensed
    position matches which reference pixel.
    """
    Hl, Wl = coarse_warp.shape[-2:]
    f_gt = resize_flow(flow_gt, (Hl, Wl))
    err = ((coarse_warp - f_gt).pow(2).sum(dim=1) + eps ** 2).sqrt()
    v = (F.interpolate(valid[:, None].float(), size=(Hl, Wl),
                       mode="nearest")[:, 0] > 0.5).float()
    return (err * v).sum() / (v.sum() + eps)


def matchability_loss(matches: List[torch.Tensor],
                      stage_flows: List[torch.Tensor],
                      flow_gt: torch.Tensor, valid: torch.Tensor,
                      sizes: List[tuple], sigma: float):
    """BCE between predicted matchability and exp(-|e|/sigma) targets.

    `matches` and `stage_flows` are aligned stage by stage (coarse F0 and
    each refinement level); each match map lives at the resolution given by
    the corresponding entry of `sizes`. The endpoint-error target is
    detached so the matchability head learns a pure confidence estimate.
    """
    total = 0.0
    n = 0
    for m, f, (Hl, Wl) in zip(matches, stage_flows, sizes):
        e = ((f - flow_gt).pow(2).sum(dim=1) + 1e-8).sqrt().detach()
        e_l = F.interpolate(e.unsqueeze(1), size=(Hl, Wl), mode="bilinear",
                            align_corners=False)[:, 0] * (Hl / flow_gt.shape[-2])
        target = torch.exp(-e_l / sigma)
        v_l = (F.interpolate(valid[:, None].float(), size=(Hl, Wl),
                             mode="nearest")[:, 0] > 0.5).float()
        # F.binary_cross_entropy is banned inside autocast regions; compute
        # the BCE manually in fp32 (log-form, identical to reduction="none").
        m32 = m[:, 0].float().clamp(1e-7, 1.0 - 1e-7)
        t32 = target.float().clamp(1e-7, 1.0 - 1e-7)
        bce = -(t32 * m32.log() + (1.0 - t32) * (1.0 - m32).log())
        total = total + (bce * v_l).sum() / (v_l.sum() + 1e-6)
        n += 1
    return total / max(n, 1)


def geo_rbr_losses(cfg: GeoRBRConfig, out, flow_gt: torch.Tensor,
                   valid: torch.Tensor):
    """Computes the total loss and its components from a model forward.

    Paper-faithful Eq. 20: L = L_flow + lr*L_rec + lb*L_bridge + ls*L_smooth
    with the raw component magnitudes (no loss balancing). For the
    LoRetta-style Stage II an additional matchability term L_match is
    included when the model emits match maps.
    """
    flows = [out["f0"]] + out["flows"]  # F0 .. FK
    l_flow = flow_loss(flows, flow_gt, valid, cfg.gamma, cfg.eps_charbonnier)
    l_rec = torch.zeros((), device=flow_gt.device)
    if "rec_loss_s" in out and out["rec_loss_s"] is not None:
        # The slot-decoder reconstruction can explode mid-run (pie_temp e37,
        # centered e84, lo e8, lo6 e13). NaN passes through clamp untouched,
        # so neutralize it first: the replacement carries zero gradient and
        # lets GradScaler/backward continue cleanly on the other terms.
        l_rec = (out["rec_loss_s"] + out["rec_loss_t"])
        l_rec = torch.nan_to_num(l_rec, nan=200.0, posinf=200.0,
                                 neginf=0.0).clamp(max=200.0)
    l_bridge = bridge_loss(out["bridges_s"], out["bridges_t"], flow_gt, valid,
                           cfg.eps_charbonnier)
    l_smooth = smooth_loss(out["final"], cfg.eps_charbonnier)
    comps = {"flow": l_flow, "rec": l_rec, "bridge": l_bridge,
             "smooth": l_smooth}
    total = (comps["flow"] + cfg.lambda_rec * comps["rec"]
             + cfg.lambda_bridge * comps["bridge"]
             + cfg.lambda_smooth * comps["smooth"])
    if out.get("coarse_warp") is not None:
        l_coarse = coarse_warp_loss(out["coarse_warp"], flow_gt, valid,
                                    cfg.eps_charbonnier)
        comps["coarse"] = l_coarse
        total = total + cfg.lambda_coarse * l_coarse
    if out.get("bridges_s") is not None and cfg.lambda_nce > 0.0:
        lvl = cfg.nce_level
        l_nce = nce_matching_loss(out["bridges_s"][lvl], out["bridges_t"][lvl],
                                  flow_gt, valid, cfg.nce_radius,
                                  cfg.nce_temperature)
        comps["nce"] = l_nce
        total = total + cfg.lambda_nce * l_nce
    if out.get("matches") is not None:
        sizes = ([cfg.feature_sizes[cfg.lo_level]]
                 + [cfg.feature_sizes[l] for l in cfg.lo_refine_levels])
        stage_flows = [out["f0"]] + out["flows"]
        match_list = [out["coarse_match"]] + out["matches"]
        if len(match_list) == len(stage_flows):
            l_match = matchability_loss(match_list, stage_flows, flow_gt,
                                        valid, sizes, cfg.match_sigma)
            comps["match"] = l_match
            total = total + cfg.lambda_match * l_match
    return total, comps
