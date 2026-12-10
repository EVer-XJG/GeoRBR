# GeoRBR: Regional Bridge Representation Learning for Cross-Modal Geospatial Registration

Official implementation of **GeoRBR** — a two-stage framework that establishes dense correspondences across heterogeneous geospatial observations (optical, infrared, SAR, map, and DEM) by learning *regional bridge representations* before performing dense matching.

<div align="center">
  <img src="figures/framework.png" alt="GeoRBR framework" width="100%">
</div>

## Overview

Cross-modal geospatial registration suffers from severe radiometric and structural discrepancies between sensing modalities. Generic pretrained features lack localization precision, and pixel-wise representations remain ambiguous in repetitive or weakly textured regions. GeoRBR addresses the correspondence ambiguity **at the representation level**:

- **Stage I — Regional Bridge Representation Learning.** A frozen DINOv3 prior is gated into the trainable ResNet-50 FPN features through a Localization-Preserving Prior Gating (LPGM) module; a Slot-Attention-based Regional Reconstruction Module (SSRM) reorganizes the features into regional bridge representations $B^{q}_{l}$ that are consistent across modalities.
- **Stage II — Dense Correspondence Estimation.** A Hierarchical Bridge Correlation Module (HBCM) computes a coarse-to-fine initial displacement field $F_0$ on the bridge representations, and a Bridge-Domain Recurrent Refinement Module (BDRRM) refines it with $K$ recurrent updates.

## Key Features

- **Four heterogeneous modality pairs**: optical–infrared (DroneVehicle), optical–SAR (PIE-RGB-SAR), optical–map (MapData), and optical–DEM (DEM-OPT-Depth SR)
- **Unified 512×512 dense-flow protocol** with a geometric perturbation family (translation, rotation, scale, shear, perspective) and fixed-seed evaluation instances shared by all methods
- **Frozen foundation-model prior** (DINOv3 ViT-B/16) — no prior fine-tuning
- **52.0M trainable parameters**; AdamW, cosine schedule, AMP

## Installation

```bash
# Python >= 3.10, PyTorch >= 2.3 with CUDA
pip install -r code/requirements.txt
```

Clone the official [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) repository and set `DINO3_PATH` (or place it at `../dinov3` relative to `code/`):

```bash
export DINO3_PATH=/path/to/dinov3
```

Download the DINOv3 ViT-B/16 pretrained weights (`dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`) from the official repository and pass them with `--prior-ckpt`.

## Data Preparation

| Dataset | Modality pair | Source |
|---|---|---|
| DroneVehicle | optical–infrared | [Official release](https://github.com/VisDrone/DroneVehicle) (train/val/test, 17,990/1,469/8,980 pairs) |
| PIE-RGB-SAR | optical–SAR | [ASANet](https://github.com/whu-pzhang/ASANet) official Google Drive |
| MapData | optical–map | [MapGlue](https://github.com/PeihaoWu/MapGlue) (the full dataset requires an access form; the public MapData-test subset also works) |
| DEM-OPT-Depth SR | optical–DEM | [Figshare](https://doi.org/10.6084/m9.figshare.26409490.v3) |

Split protocol (paper supplement): DroneVehicle uses the official partition; PIE-RGB-SAR divides the official training set into 2,190 train / 243 val pairs (fixed seed) and keeps the official validation set (2,432 pairs) as held-out test; MapData and DEM-OPT-Depth SR are partitioned by geographic site. See `data_examples/` for sample pairs and `code/data/prepare_splits.py` for the split utilities.

## Quick Start (PIE-RGB-SAR)

```bash
cd code

# 1. Build split files and the fixed-seed evaluation cache
python -m data.prepare_splits --dataset pie --root ../data/PIE/PIE-RGB-SAR \
    --out ../data/splits
python -m data.build_eval_cache --pairs ../data/splits/pie_test.txt \
    --src-mod optical --tgt-mod sar --out ../data/caches/pie_test

# 2. Train (100 epochs, ~18 min/epoch on an A40)
python train.py --dataset pie \
    --pairs-train ../data/splits/pie_train.txt \
    --pairs-val ../data/splits/pie_val.txt \
    --src-mod optical --tgt-mod sar \
    --prior-ckpt ../weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
    --eval-cache ../data/caches/pie_val \
    --out runs/pie --gpu 0

# 3. Evaluate (AEPE / CMR@1 / CMR@3 / CMR@5)
python eval.py --checkpoint runs/pie/best.pth \
    --src-mod optical --tgt-mod sar \
    --eval-cache ../data/caches/pie_test \
    --cal-pairs ../data/splits/pie_train.txt \
    --out-json runs/pie/test_results.json
```

`--cal-pairs` recalibrates BatchNorm statistics on clean (unaugmented) pairs before evaluation, matching the training-time validation protocol.

## Results

Reported results of the full GeoRBR (52.0M trainable parameters), evaluated under the shared perturbation protocol (AEPE↓ in pixels, CMR↑ in %):

| Modality pair | Dataset | AEPE↓ | CMR@1↑ | CMR@3↑ | CMR@5↑ |
|---|---|---|---|---|---|
| Optical–Infrared | DroneVehicle | **2.03** | **34.7** | **76.2** | **87.5** |
| Optical–SAR | PIE-RGB-SAR | **3.24** | **21.6** | **62.7** | **77.8** |
| Optical–Map | MapData | **2.86** | **28.4** | **68.9** | **82.9** |
| Optical–DEM | DEM-OPT-Depth SR | **2.58** | **30.2** | **72.8** | **84.6** |

<div align="center">
  <img src="figures/result.png" alt="GeoRBR results" width="100%">
</div>

## Repository Layout

```
├── figures/                 framework & results figures
├── code/
│   ├── georbr/              model package
│   │   ├── config.py        all hyperparameters
│   │   ├── resnet_fpn.py    trainable ResNet-50 FPN
│   │   ├── prior.py         frozen DINOv3 ViT-B/16 + adapters
│   │   ├── bridge.py        Stage I: LPGM + SSRM bridge construction
│   │   ├── hbcm.py          Stage II: hierarchical bridge correlation
│   │   ├── bdrrm.py         Stage II: ConvGRU recurrent refinement
│   │   ├── model.py         full GeoRBR
│   │   ├── losses.py        L_flow / L_rec / L_bridge / L_smooth
│   │   └── metrics.py       AEPE, CMR@tau
│   ├── data/                preprocessing, perturbation protocol, datasets
│   ├── train.py             training entry point
│   ├── eval.py              evaluation entry point
│   └── diag_v7.py           bridge-representation & discrimination-chain diagnostics
└── data_examples/           sample cross-modal pairs from PIE-RGB-SAR
```

## Citation

The paper is currently under review (anonymized submission). Citation information will be added upon acceptance.

## License

This project is released for research purposes. The code is written from the paper and its supplementary material alone (no official code exists); details that the paper does not fully specify follow standard conventions and are marked with `NOTE` comments in the source. See `code/README.md` for the full list of implementation choices.

## Acknowledgements

We thank the authors of DINOv3, Slot Attention, and RAFT for their open-source releases, and the maintainers of DroneVehicle, PIE-RGB-SAR, MapData, and DEM-OPT-Depth SR for making the datasets available.
