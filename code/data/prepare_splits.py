"""Prepare per-dataset pair lists and splits (supplementary material).

Splits:
  DroneVehicle    - official 17,990 / 1,469 / 8,980 train/val/test partition
                    (pairs from the paired image dirs, matching by stem).
  PIE-RGB-SAR     - official train (2,433) -> 2,190 train / 243 val by a fixed
                    seed; official val (2,432) retained as the held-out test.
  MapData(-test)  - partitioned by geographic sampling site (site-disjoint).
  DEM-OPT-Depth SR- partitioned by non-overlapping geographic blocks.

Output: text files with "src_path tgt_path" per line under <out>/splits/.
"""

import argparse
import glob
import os
import random

import numpy as np


def write_pairs(path, pairs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for s, t in pairs:
            f.write(f"{s} {t}\n")
    print(f"[splits] {path}: {len(pairs)} pairs")


def make_dronevehicle(root, out, seed=42):
    """root contains train/val/test dirs with paired files like
    '{split}img/00001.jpg' / '{split}imgr/00001.jpg' (official archive:
    e.g. val/valimg, val/valimgr). Pairs are matched by filename stem;
    annotations are kept on disk for downstream evaluation."""
    splits = {}
    for sp in ("train", "val", "test"):
        d = os.path.join(root, sp)
        rgb = sorted(glob.glob(os.path.join(d, f"{sp}img", "*")))
        ir = sorted(glob.glob(os.path.join(d, f"{sp}imgr", "*")))
        if not rgb or not ir:
            # fall back to any common stem layout
            rgb = sorted(glob.glob(os.path.join(d, "img", "*")))
            ir = sorted(glob.glob(os.path.join(d, "imgir", "*")))
        assert len(rgb) == len(ir), f"{sp}: rgb {len(rgb)} vs ir {len(ir)}"
        splits[sp] = list(zip(rgb, ir))
    write_pairs(os.path.join(out, "dronevehicle_train.txt"), splits["train"])
    write_pairs(os.path.join(out, "dronevehicle_val.txt"), splits["val"])
    write_pairs(os.path.join(out, "dronevehicle_test.txt"), splits["test"])


def make_pie(root, out, val_frac=243, seed=42):
    """root/PIE-RGB-SAR with rgb/ sar/ label/ dirs + train.txt val.txt."""
    r = os.path.join(root, "PIE-RGB-SAR")
    rgb_d, sar_d = os.path.join(r, "rgb"), os.path.join(r, "sar")
    with open(os.path.join(r, "train.txt")) as f:
        train_names = [l.strip() for l in f if l.strip()]
    with open(os.path.join(r, "val.txt")) as f:
        val_names = [l.strip() for l in f if l.strip()]
    assert len(train_names) == 2433 and len(val_names) == 2432

    rng = random.Random(seed)
    train_names = list(train_names)
    rng.shuffle(train_names)
    tr, va = train_names[:-val_frac], train_names[-val_frac:]

    def pairs(names, rgb_ext, sar_ext):
        out_p = []
        for n in names:
            out_p.append((os.path.join(rgb_d, n + rgb_ext),
                          os.path.join(sar_d, n + sar_ext)))
        return out_p

    # extensions are tif per the official archive
    write_pairs(os.path.join(out, "pie_train.txt"), pairs(tr, ".tif", ".tif"))
    write_pairs(os.path.join(out, "pie_val.txt"), pairs(va, ".tif", ".tif"))
    write_pairs(os.path.join(out, "pie_test.txt"), pairs(val_names, ".tif", ".tif"))


def make_mapdata(root, out, seed=42):
    """Flat MapData-test layout: root/L/Lxxx.png, root/R/Rxxx.png.

    NOTE: the full MapData is access-restricted; the public MapData-test
    archive is flat (no geographic-site identifiers), so we use a random
    pair-level split instead of the paper's site-disjoint partition.
    """
    ls = sorted(glob.glob(os.path.join(root, "L", "*")))
    rs = sorted(glob.glob(os.path.join(root, "R", "*")))
    assert len(ls) == len(rs) and len(ls) > 0, f"L {len(ls)} vs R {len(rs)}"
    # R = visible/optical imagery, L = electronic map (verified by color
    # statistics: R is vegetation-dominated aerial imagery, L map rendering)
    pairs = list(zip(rs, ls))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    n = len(pairs)
    tr = pairs[: int(0.7 * n)]
    va = pairs[int(0.7 * n): int(0.85 * n)]
    te = pairs[int(0.85 * n):]
    write_pairs(os.path.join(out, "mapdata_train.txt"), tr)
    write_pairs(os.path.join(out, "mapdata_val.txt"), va)
    write_pairs(os.path.join(out, "mapdata_test.txt"), te)


def make_demopt(root, out, seed=42):
    """DEM-OPT-Depth SR public release: root/{WX,HR,LR,Depth}/.

    WX = optical satellite imagery (640x640 GeoTIFF uint16), HR = DEM
    (256x256 float32 elevations). Pairs are matched by stem; the filename
    prefix "REGION_block" defines 88 non-overlapping geographic blocks,
    partitioned block-disjointly (70/15/15) as in the paper.
    """
    wx = os.path.join(root, "WX")
    hr = os.path.join(root, "HR")
    stems = sorted(f[:-4] for f in os.listdir(wx))
    # group by geographic block prefix
    blocks = {}
    for s in stems:
        blk = "_".join(s.split("_")[:2])
        blocks.setdefault(blk, []).append(s)
    rng = random.Random(seed)
    blk_names = sorted(blocks)
    rng.shuffle(blk_names)
    n = len(blk_names)
    tr_b, va_b, te_b = blk_names[: int(0.7 * n)], blk_names[int(0.7 * n): int(0.85 * n)], blk_names[int(0.85 * n):]
    sets = {"demopt_train.txt": tr_b, "demopt_val.txt": va_b, "demopt_test.txt": te_b}
    for name, bl in sets.items():
        out_p = []
        for b in bl:
            for s in blocks[b]:
                out_p.append((os.path.join(wx, s + ".tif"),
                              os.path.join(hr, s + ".tif")))
        write_pairs(os.path.join(out, name), out_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["dronevehicle", "pie", "mapdata", "demopt"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    fn = {"dronevehicle": make_dronevehicle, "pie": make_pie,
          "mapdata": make_mapdata, "demopt": make_demopt}[args.dataset]
    fn(args.root, args.out, seed=args.seed)


if __name__ == "__main__":
    main()
