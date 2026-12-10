# Dataset Examples

Sample cross-modal pairs extracted from **PIE-RGB-SAR** (Zhang et al. 2024,
via the [ASANet](https://github.com/whu-pzhang/ASANet) project), used for
optical–SAR registration:

| File | Content |
|---|---|
| `pie_sample_rgb.png` | optical image, 256×256, RGB |
| `pie_sample_sar.png` | SAR image, 256×256, single-channel (paired with the above) |
| `pie_sample2_rgb.png` | optical image, 256×256, RGB (second site) |
| `pie_sample2_sar.png` | SAR image, 256×256, single-channel (paired with the above) |

The paired images are spatially corresponding: the training protocol resizes
each pair to 512×512 and applies a shared geometric perturbation
(translation ±64 px, rotation ±15°, scale [0.85, 1.15], shear ±0.10,
perspective ±0.04) to produce a dense ground-truth displacement field. The
target image is warped by the ground-truth field before the per-modality
preprocessing; evaluation instances are cached with fixed seeds so that all
methods are compared on identical pairs (see
`code/data/perturbation.py` and `code/data/build_eval_cache.py`).

## Getting the full datasets

| Dataset | Modality pair | Source |
|---|---|---|
| DroneVehicle | optical–infrared | [Official release](https://github.com/VisDrone/DroneVehicle) |
| PIE-RGB-SAR | optical–SAR | [ASANet](https://github.com/whu-pzhang/ASANet) Google Drive |
| MapData | optical–map | [MapGlue](https://github.com/PeihaoWu/MapGlue) (full set needs an access form; MapData-test is public) |
| DEM-OPT-Depth SR | optical–DEM | [Figshare](https://doi.org/10.6084/m9.figshare.26409490.v3) |
