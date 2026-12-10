"""GeoRBR configuration.

All hyperparameters follow the paper (AAAI2027_28559_GeoRBR) main text and
supplementary material, Table 3 ("Default GeoRBR architecture and module
configuration") and the Optimization paragraph.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class GeoRBRConfig:
    # ---- Input ----
    img_size: int = 512                      # 512 x 512 inputs (train & eval)

    # ---- Visual encoder (trainable localization stream) ----
    # ResNet-50 FPN, four levels, strides {4, 8, 16, 32}, 256 ch/level.
    backbone: str = "resnet50"
    fpn_channels: int = 256
    pyramid_strides: Tuple[int, ...] = (4, 8, 16, 32)
    # Trunk ResNet is shared between the two branches; the modality-specific
    # stems (conv1) and FPN necks are not shared. This reproduces the paper's
    # "visual encoder-FPN stems are modality-specific" statement while keeping
    # the trainable parameter count at ~52M.
    share_trunk: bool = True
    pretrained_backbone: bool = True         # ImageNet init for trunk/stem

    # ---- Frozen prior encoder (DINOv3 ViT-B/16) ----
    prior_backbone: str = "dinov3_vitb16"
    prior_patch_size: int = 16
    prior_embed_dim: int = 768
    prior_blocks: List[int] = field(default_factory=lambda: [3, 6, 9, 12])
    prior_ckpt: str = ""                     # path to .pth, set via CLI
    # single-channel modalities are replicated to 3ch for the prior pathway

    # ---- LPGM ----
    # Gate: 3x3 conv - GELU - 1x1 conv - sigmoid, 256 channels, on [X; P].
    # Adapter: 1x1 conv (768->256), normalization, GELU.
    gate_init_bias: float = 0.0              # sigmoid near 0.5 at init

    # ---- SSRM ----
    region_size: int = 8                     # overlapping 8x8 regions (feature px)
    region_stride: int = 4
    roi_out: int = 8                         # RoIAlign output 8x8
    num_slots: int = 4
    slot_dim: int = 128
    slot_iters: int = 3
    slot_proj: int = 128                     # token projection dim for slot attn
    decoder_channels: int = 256              # shared spatial-broadcast decoder
    fold_average: bool = True                # uniform averaging + coverage map

    # ---- HBCM (Stage II, coarse-to-fine) ----
    # correlation radii {4, 4, 3, 3} across the pyramid (finest -> coarsest);
    # the coarsest level uses global all-pairs correlation.
    hbcm_radii: Tuple[int, ...] = (4, 4, 3, 3)
    # subtract the spatial mean from features before cosine correlation.
    # A strong DC component makes plain cosine correlations ~1 everywhere,
    # which leaves L_flow blind to it; the consistency/reconstruction terms
    # then freely push features toward uniformity (diagnosed on PIE: pos sim
    # 0.99 with top-1 ~0%). Centering restores the discriminative gradient.
    center_corr: bool = True

    # ---- BDRRM (Stage II, recurrent refinement) ----
    gru_hidden: int = 128
    recurrent_updates: int = 4               # K = 4
    lookup_radius: int = 4                   # correlation lookup radius
    gru_res_level: int = 1                   # GRU operates at 1/4 (level 1)

    # ---- LoRetta-style Stage II (arch == "loretta") ----
    arch: str = "geo"                        # "geo" (paper HBCM+BDRRM) | "loretta"
    lo_level: int = 2                        # locator pyramid index (0-based, L3 = 32x32)
    lo_dim: int = 512                        # multi-view transformer width
    lo_depth: int = 8                        # transformer blocks
    lo_heads: int = 8
    lo_out_dim: int = 256                    # contextualized descriptor dim
    lo_pos_dim: int = 256                    # Fourier position-embedding dim
    lo_match_temp: float = 0.1               # matching softmax temperature
    lo_refine_levels: Tuple[int, ...] = (2, 1, 0)  # L3 -> L2 -> L1
    lo_corr_radii: Tuple[int, ...] = (5, 3, 2)
    lo_hidden: int = 256                     # refiner hidden width
    lo_blocks: int = 8                       # ResidualBlocks per refiner level
    lo_res_embed: int = 32                   # residual (warp, matchability) embedding

    # ---- Loss ----
    gamma: float = 0.8                       # recurrent prediction weights
    lambda_rec: float = 0.1                  # regional reconstruction
    lambda_bridge: float = 0.2               # bridge consistency
    lambda_smooth: float = 0.01              # smoothness
    lambda_match: float = 0.5                # matchability BCE (loretta arch)
    lambda_coarse: float = 1.0               # direct coarse-warp AEPE (loretta)
    match_sigma: float = 4.0                 # px scale of the matchability target
    lambda_nce: float = 0.0                  # local NCE matching on bridge features
    nce_level: int = 0                       # pyramid level for the NCE loss (L1)
    nce_radius: int = 4
    nce_temperature: float = 0.1
    bridge_neg_weight: float = 1.0           # hard-negative repulsion in L_bridge
    bridge_neg_radius: int = 2               # negative window radius
    bridge_pos_margin: float = 0.3           # cosine margin for the positive pull
    eps_charbonnier: float = 1e-3

    # ---- Optimization ----
    epochs: int = 100
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    warmup_lr: float = 3e-6
    grad_clip: float = 1.0
    amp: bool = True
    betas: Tuple[float, float] = (0.9, 0.999)

    # ---- Data ----
    num_workers: int = 4
    # geometric perturbation ranges (standard protocol, Table 2 of supp.)
    pert_translation: float = 64.0           # px, H/V in [-64, 64]
    pert_rotation: float = 15.0              # deg, [-15, 15]
    pert_scale: Tuple[float, float] = (0.85, 1.15)
    pert_shear: float = 0.10                 # H/V shear in [-0.10, 0.10]
    pert_perspective: float = 0.04           # fraction of W/H, [-0.04, 0.04]
    # strong OOD ranges (used only for the OOD analysis)
    ood_translation: float = 96.0
    ood_rotation: float = 25.0
    ood_scale: Tuple[float, float] = (0.75, 1.25)
    ood_shear: float = 0.15
    ood_perspective: float = 0.08

    # photometric augmentation flags (modality-specific, see supp.)
    photo_aug: bool = True

    @property
    def num_levels(self) -> int:
        return len(self.pyramid_strides)

    @property
    def feature_sizes(self) -> List[Tuple[int, int]]:
        """(H, W) of each pyramid level for a 512x512 input."""
        return [(self.img_size // s, self.img_size // s) for s in self.pyramid_strides]

    @property
    def gru_size(self) -> Tuple[int, int]:
        return self.feature_sizes[self.gru_res_level - 1]
