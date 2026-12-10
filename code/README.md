# GeoRBR — code

Reproduction of *GeoRBR: Regional Bridge Representation Learning for
Cross-Modal Geospatial Registration*, based solely on the paper and its
supplementary material.

## Layout

```
code/
  georbr/            model package
    config.py        all hyperparameters (supp. Table 3)
    resnet_fpn.py    trainable ResNet-50 FPN (strides {4,8,16,32})
    prior.py         frozen DINOv3 ViT-B/16 + adapters
    bridge.py        Stage I: LPGM conditioning + SSRM bridge construction
    ssrm.py          Slot Attention + shared spatial-broadcast decoder
    hbcm.py          hierarchical (coarse-to-fine) bridge correlation
    bdrrm.py         ConvGRU recurrent bridge-space refinement
    lo_locator.py    experimental LoRetta-style affine locator (--arch loretta)
    lo_refiner.py    experimental LoRetta-style multi-scale refiner
    model.py         full GeoRBR
    losses.py        L_flow / L_rec / L_bridge / L_smooth (+ L_match/L_nce)
    metrics.py       AEPE, CMR@tau
  data/              preprocessing, perturbation protocol, datasets,
                     fixed-eval-instance cache builder, split utilities
  train.py           training entry point
  eval.py            evaluation entry point
  diag_v7.py         bridge fingerprint & discrimination-chain diagnostics
  diag_energy.py     slot-energy probe
```

## Pipeline

1. **Prepare data** (see `../data_examples/README.md` for per-dataset
   sources and sample pairs; `data/prepare_splits.py` builds the split
   files).
2. **Build fixed eval instances**:
   ```bash
   python -m data.build_eval_cache --pairs test_pairs.txt \
       --src-mod optical --tgt-mod infrared --out ../data/caches/dronevehicle_test
   ```
3. **Train** (GPU 0):
   ```bash
   python train.py --dataset dronevehicle --pairs-train train_pairs.txt \
       --pairs-val val_pairs.txt --src-mod optical --tgt-mod infrared \
       --prior-ckpt ../weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
       --eval-cache ../data/caches/dronevehicle_val --out runs/dronevehicle --gpu 0
   ```
4. **Evaluate**:
   ```bash
   python eval.py --checkpoint runs/dronevehicle/best.pth \
       --eval-cache ../data/caches/dronevehicle_test \
       --src-mod optical --tgt-mod infrared --cal-pairs train_pairs.txt --gpu 0
   ```

## Key hyperparameters (paper supp.)

| item | value |
|---|---|
| input | 512x512 |
| visual encoder | ResNet-50 FPN, strides {4,8,16,32}, 256 ch |
| prior | DINOv3 ViT-B/16 frozen, blocks {3,6,9,12} |
| SSRM | 8x8 regions stride 4, RoIAlign 8x8, 4 slots (dim 128), 3 iters |
| HBCM | global at coarsest; radii {4,4,3,3} |
| BDRRM | ConvGRU hidden 128 @ 1/4, K = 4 |
| losses | gamma 0.8; lr 0.1, lb 0.2, ls 0.01; eps 1e-3 |
| optimizer | AdamW lr 3e-4, wd 1e-4, bs 8, 100 epochs, cosine, 5-epoch warmup from 3e-6, grad clip 1.0, AMP |

## Deviations from the paper

The code is written from the paper text alone (no official code exists).
Points where the paper does not fully specify a detail and a standard choice
was made are marked with `NOTE` comments in the source. The most important:

* The exact ResNet-50 FPN weight-sharing layout is not fully specified;
  we share the trunk (layer1..4) between branches with modality-specific
  stems (conv1) and FPN necks, which lands the trainable parameter count
  near the reported 52.0M.
* The BDRRM correlation lookup radius is not stated; we use 4 (RAFT
  convention).
* The GRU operates at pyramid level 1 (1/4 resolution), with the flow delta
  bilinearly upsampled by 4x. (A 1/8 GRU saturated at ~20px AEPE on the
  optical-SAR pair; the finer GRU preserves level-1 correlation detail and
  is also faster since the level-1 cues need no downsampling.)
* The slot decoder details (number of conv layers) follow the standard
  spatial-broadcast slot-attention decoder.
* MapData: only the public MapData-test subset is available; the full
  MapData requires an access form.

## Experimental extensions

`--arch loretta` switches Stage II to a LoRetta-style learned locator
(cross-view transformer + softmax matching + affine prior) with a
multi-scale residual refiner and matchability prediction, plus optional
local-NCE matching losses (`--lambda-nce`) on the bridge features. These
paths are experimental and are not part of the paper's architecture.
