"""GeoRBR: Regional Bridge Representation Learning for Cross-Modal
Geospatial Registration.

Two-stage architecture:
  Stage I  - LPGM conditions the trainable ResNet-50 FPN features with frozen
             DINOv3 priors; SSRM reorganizes them into regional bridge
             representations B^s_l, B^t_l.
  Stage II - HBCM computes a coarse-to-fine initial displacement field F0;
             BDRRM refines it with K recurrent updates in bridge space.

The source and target visual encoder-FPN stems are modality-specific; the
prior encoder, adapters, gates, slot attention, slot decoder and bridge
projections are shared.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

import torchvision

from .bdrrm import BDRRM
from .bridge import BridgeBranch
from .config import GeoRBRConfig
from .hbcm import HBCM
from .prior import PriorEncoder
from .ssrm import SSRMStack


class GeoRBR(nn.Module):
    def __init__(self, cfg: GeoRBRConfig, channels: Tuple[int, int],
                 vit: nn.Module = None, with_prior: bool = True,
                 with_ssrm: bool = True, lpgm_mode: str = "gate"):
        """channels: (C_source_native, C_target_native).

        lpgm_mode: "gate" (default LPGM), "add" (w/o LPGM ablation:
        direct addition of priors), "none" (drop priors).
        """
        super().__init__()
        self.cfg = cfg
        self.with_prior = with_prior
        self.with_ssrm = with_ssrm
        self.lpgm_mode = lpgm_mode

        # ResNet trunk (layer1..4): shared across branches by default;
        # modality-specific stems (conv1) and FPN necks are always separate.
        if cfg.share_trunk:
            from .resnet_fpn import build_pretrained_resnet50, ResTrunk
            resnet = build_pretrained_resnet50() if cfg.pretrained_backbone \
                else torchvision.models.resnet50(weights=None)
            trunk_s = trunk_t = ResTrunk(resnet)
        else:
            trunk_s = trunk_t = None

        # shared Stage-I components (gates, slots, projections) per paper
        lpgm_gates = nn.ModuleList(
            [self._make_lpgm(cfg) for _ in range(cfg.num_levels)])
        ssrm = SSRMStack(cfg) if with_ssrm else None
        proj = nn.ModuleList([self._make_proj(cfg) for _ in range(cfg.num_levels)])

        self.branch_s = BridgeBranch(cfg, channels[0], trunk=trunk_s,
                                     lpgm=lpgm_gates, ssrm=ssrm, proj=proj,
                                     with_ssrm=with_ssrm, lpgm_mode=lpgm_mode)
        self.branch_t = BridgeBranch(cfg, channels[1], trunk=trunk_t,
                                     lpgm=lpgm_gates, ssrm=ssrm, proj=proj,
                                     with_ssrm=with_ssrm, lpgm_mode=lpgm_mode)

        self.prior = None
        if with_prior:
            self.prior = PriorEncoder(cfg, vit=vit)

        self.hbcm = None
        self.bdrrm = None
        self.locator = None
        self.refiner = None
        if cfg.arch == "loretta":
            from .lo_locator import LoLocator
            from .lo_refiner import LoRefiner
            self.locator = LoLocator(cfg)
            self.refiner = LoRefiner(cfg)
        else:
            self.hbcm = HBCM(cfg)
            self.bdrrm = BDRRM(cfg)

    @staticmethod
    def _make_lpgm(cfg):
        from .bridge import LPGM
        return LPGM(cfg.fpn_channels, cfg.gate_init_bias)

    @staticmethod
    def _make_proj(cfg):
        from .ssrm import BridgeProjection
        return BridgeProjection(3 * cfg.fpn_channels, cfg.fpn_channels)

    def _priors(self, img, sizes):
        if self.prior is None:
            return None
        return self.prior(img, sizes)

    def forward(self, img_s: torch.Tensor, img_t: torch.Tensor,
                prior_s: Optional[torch.Tensor] = None,
                prior_t: Optional[torch.Tensor] = None,
                ret_aux: bool = True) -> Dict[str, torch.Tensor]:
        """img_s/img_t: native-channel inputs (B, C, H, W).

        prior_s/prior_t: preprocessed 3-channel prior-pathway inputs. If the
        model carries no prior encoder they are ignored.
        """
        cfg = self.cfg
        sizes = cfg.feature_sizes
        ps = self._priors(prior_s, sizes) if prior_s is not None else None
        pt = self._priors(prior_t, sizes) if prior_t is not None else None

        bs, rec_s, zs = self.branch_s(img_s, priors=ps, ret_rec_loss=ret_aux)
        bt, rec_t, zt = self.branch_t(img_t, priors=pt, ret_rec_loss=ret_aux)

        if self.locator is not None:
            f0, coarse_warp, coarse_match = self.locator(bs, bt)
            f0 = torch.nan_to_num(f0)
            flows, matches = self.refiner(bs, bt, f0, coarse_match)
            flows = [torch.nan_to_num(f) for f in flows]  # [F1, F2, F3]
            out = {"f0": f0, "flows": flows, "final": flows[-1],
                   "bridges_s": bs, "bridges_t": bt,
                   "coarse_warp": coarse_warp,
                   "coarse_match": coarse_match,
                   "matches": matches}
        else:
            f0 = torch.nan_to_num(self.hbcm(bs, bt))
            flows = [torch.nan_to_num(f) for f in self.bdrrm(bs, bt, f0)]  # [F1 .. FK]
            out = {"f0": f0, "flows": flows, "final": flows[-1],
                   "bridges_s": bs, "bridges_t": bt}
        # rec losses are scalars (cheap); z_lists are kept only for analysis
        out["rec_loss_s"] = rec_s
        out["rec_loss_t"] = rec_t
        if ret_aux:
            out["z_s"] = zs
            out["z_t"] = zt
        return out

    def count_trainable(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6

    def enable_compile(self):
        """torch.compile the heavy non-checkpointed modules (optional)."""
        import torch
        if not torch.cuda.is_available():
            return
        try:
            self.branch_s = torch.compile(self.branch_s)
            self.branch_t = torch.compile(self.branch_t)
            print("[model] torch.compile enabled on branches")
        except Exception as e:  # noqa: BLE001
            print(f"[model] torch.compile failed: {e}")
