"""Trainable localization stream: ResNet-50 FPN with four levels.

Per the paper, a trainable visual encoder + FPN extracts multi-scale
localization features X^q_l (l = 1..4, strides {4, 8, 16, 32}, 256 ch).
The source and target visual encoder-FPN stems are modality-specific
(they handle the native channel count, e.g. 1 for IR/SAR/DEM), while the
ResNet trunk (layer1..layer4) can be shared between branches to keep the
trainable parameter count close to the paper's 52.0M.

Feature levels:
    C2 (stride 4)  <- layer1,  C3 (stride 8) <- layer2,
    C4 (stride 16) <- layer3,  C5 (stride 32) <- layer4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .config import GeoRBRConfig


def build_pretrained_resnet50():
    try:
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
    except AttributeError:  # very old torchvision
        weights = None
    return torchvision.models.resnet50(weights=weights)


class Stem(nn.Module):
    """Modality-specific stem: conv1 (C->64, s2) + bn1 + relu + maxpool (s2).

    Output has stride 4. For 1-channel modalities the conv1 filter is
    initialized by averaging the RGB pretrained filters so activation
    statistics remain similar to the ImageNet initialization.
    """

    def __init__(self, in_channels: int, resnet: nn.Module):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2,
                               padding=3, bias=False)
        if in_channels == 3:
            self.conv1.weight.data.copy_(resnet.conv1.weight.data)
        else:
            with torch.no_grad():
                self.conv1.weight.copy_(resnet.conv1.weight.mean(dim=1, keepdim=True))
        self.bn1 = nn.BatchNorm2d(64)
        self.bn1.load_state_dict(resnet.bn1.state_dict())
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.maxpool(self.relu(self.bn1(self.conv1(x))))


class ResTrunk(nn.Module):
    """Shared trunk: layer1..layer4 of ResNet-50.

    Input is a stride-4 feature (stem output); returns C2..C5
    (strides 4, 8, 16, 32)."""

    def __init__(self, resnet: nn.Module):
        super().__init__()
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


class FPNNeck(nn.Module):
    """Standard top-down FPN producing 256-channel features per level."""

    def __init__(self, in_channels=(256, 512, 1024, 2048), out_channels=256):
        super().__init__()
        self.laterals = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels
        ])
        self.outs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels
        ])
        # initialize lateral weights with normal init (FPN paper)
        for m in self.laterals:
            nn.init.normal_(m.weight, std=0.01)

    def forward(self, feats):
        # feats: finest -> coarsest (C2..C5)
        lat = [l(f) for l, f in zip(self.laterals, feats)]
        pyr = [None] * len(lat)
        pyr[-1] = lat[-1]
        for i in range(len(lat) - 2, -1, -1):
            pyr[i] = lat[i] + F.interpolate(
                pyr[i + 1], size=lat[i].shape[-2:], mode="nearest")
        return [o(p) for o, p in zip(self.outs, pyr)]


class VisualEncoder(nn.Module):
    """Visual encoder-FPN stem for one modality branch.

    `trunk` may be shared across branches (pass the same ResTrunk instance).
    """

    def __init__(self, cfg: GeoRBRConfig, in_channels: int = 3,
                 trunk: ResTrunk = None):
        super().__init__()
        # resnet is only used to initialize the modality-specific stem; the
        # trunk itself may be shared and passed in from outside.
        self.resnet = build_pretrained_resnet50() if cfg.pretrained_backbone \
            else torchvision.models.resnet50(weights=None)
        if trunk is None:
            trunk = ResTrunk(self.resnet)
        self.stem = Stem(in_channels, self.resnet)
        self.resnet = None  # stem weights copied; free the reference
        self.trunk = trunk
        self.fpn = FPNNeck(
            in_channels=(256, 512, 1024, 2048),
            out_channels=cfg.fpn_channels,
        )

    def forward(self, x):
        """x: (B, C_native, H, W) -> list of (B, 256, H/s, W/s), s in {4,8,16,32}."""
        return self.fpn(self.trunk(self.stem(x)))
