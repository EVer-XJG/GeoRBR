"""Stage I: regional bridge representation learning.

LPGM (Localization-Preserving Prior Gating) selectively conditions the
multi-scale localization features X^q_l with frozen foundation-model priors
P^q_l through a spatially varying gate and a residual path:

    G^q_l = sigmoid( g_l( [X^q_l; P^q_l] ) )
    Z^q_l = LN( X^q_l + G^q_l (.) P^q_l )

SSRM then reorganizes Z^q_l into regional bridge representations

    B^q_l = h_l( [Z^q_l; Zhat^q_l; |Z^q_l - Zhat^q_l|] ).

Prior adapters, LPGM gates, Slot Attention, the slot decoder and bridge
projections are shared between the source and target branches.

lpgm_mode supports the paper's Stage-I ablations:
    "gate" - full LPGM (default)
    "add"  - w/o LPGM: direct addition Z = LN(X + P)
    "none" - w/o Prior: priors removed entirely
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GeoRBRConfig
from .resnet_fpn import VisualEncoder
from .ssrm import SSRMStack, BridgeProjection


class LPGM(nn.Module):
    """Gating per pyramid level: 3x3 conv - GELU - 1x1 conv - sigmoid."""

    def __init__(self, ch: int, gate_init_bias: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(2 * ch, ch, 3, padding=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.conv2.bias)
        self.conv2.bias.data.fill_(gate_init_bias)  # sigmoid near 0.5 at init

    def forward(self, x: torch.Tensor, p: torch.Tensor):
        g = torch.sigmoid(self.conv2(self.act(self.conv1(torch.cat([x, p], dim=1)))))
        return g


def channel_ln(x: torch.Tensor) -> torch.Tensor:
    """LayerNorm over channels at each spatial position."""
    x = x.permute(0, 2, 3, 1)
    x = F.layer_norm(x, (x.shape[-1],))
    return x.permute(0, 3, 1, 2)


class BridgeBranch(nn.Module):
    """Per-modality branch: visual encoder-FPN -> LPGM conditioning -> SSRM
    -> bridge projections. One instance per modality."""

    def __init__(self, cfg: GeoRBRConfig, in_channels: int, trunk=None,
                 lpgm: nn.Module = None, ssrm: SSRMStack = None,
                 proj: nn.Module = None, with_ssrm: bool = True,
                 lpgm_mode: str = "gate"):
        super().__init__()
        self.cfg = cfg
        self.lpgm_mode = lpgm_mode
        self.encoder = VisualEncoder(cfg, in_channels=in_channels, trunk=trunk)
        self.lpgm = lpgm if lpgm is not None else nn.ModuleList(
            [LPGM(cfg.fpn_channels, cfg.gate_init_bias) for _ in range(cfg.num_levels)])
        self.ssrm = ssrm
        self.with_ssrm = with_ssrm
        self.proj = proj if proj is not None else nn.ModuleList(
            [BridgeProjection(3 * cfg.fpn_channels, cfg.fpn_channels)
             for _ in range(cfg.num_levels)])

    def forward(self, img: torch.Tensor,
                priors: Optional[List[torch.Tensor]] = None,
                ret_rec_loss: bool = True):
        """img: (B, C_native, H, W); priors: optional list of P^q_l maps.

        Returns (bridges, rec_loss, zs).
        """
        if self.cfg.arch == "loretta":
            # trunk + FPN in fp32: the FPN has no BatchNorm, and under the
            # NCE-driven sharpening feedback its fp16 activations overflow
            # (inf -> LN(inf)=NaN -> poisoned BN running stats -> the run
            # dies within an epoch; pie_lo11 e4). Cast back for the rest of
            # the pipeline, which is LayerNorm-bounded.
            with torch.autocast(device_type="cuda", enabled=False):
                xs = self.encoder(img)
            xs = [x.half() if (x.dtype == torch.float32 and x.is_cuda)
                  else x for x in xs]
        else:
            xs = self.encoder(img)
        zs = []
        for i, x in enumerate(xs):
            if self.lpgm_mode == "gate" and priors is not None:
                g = self.lpgm[i](x, priors[i])
                z = x + g * priors[i]
            elif self.lpgm_mode == "add" and priors is not None:
                z = x + priors[i]  # w/o LPGM ablation: direct addition
            else:  # "none" / no priors
                z = x
            zs.append(channel_ln(z))

        rec_loss = None
        if self.with_ssrm:
            zhats, rec_loss = self.ssrm(zs, ret_loss=ret_rec_loss)
        else:
            zhats = zs  # w/o SSRM: bridge is built directly on Z
        if self.cfg.arch == "loretta":
            # Bound the magnitudes: the NCE sharpening drives a positive
            # feedback loop in the slot decoder that multiplies feature
            # norms every epoch until fp16 overflows (pie_lo7/8/9 NaN at
            # e2-e6 with bridge loss 13.7 -> 350.6). LayerNorm caps the
            # scale; cosine matching is scale-invariant, so discrimination
            # is unaffected.
            zhats = [channel_ln(zh) for zh in zhats]
            bridges = [channel_ln(self.proj[i](zs[i], zhats[i]))
                       for i in range(len(zs))]
            return bridges, rec_loss, zs
        bridges = [self.proj[i](zs[i], zhats[i]) for i in range(len(zs))]
        return bridges, rec_loss, zs
