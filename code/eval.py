"""Evaluate a trained GeoRBR checkpoint on fixed evaluation instances.

Reports AEPE and CMR@tau for tau in {1, 3, 5} pixels over the valid mask.

Usage:
    python eval.py --checkpoint runs/dronevehicle/best.pth \\
        --eval-cache data/caches/dronevehicle_test \\
        --src-mod optical --tgt-mod infrared --gpu 0
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from georbr.config import GeoRBRConfig
from georbr.metrics import accumulate_metrics, average_metrics, compute_metrics
from georbr.model import GeoRBR
from data.dataset import CachedEvalDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--eval-cache", required=True)
    ap.add_argument("--src-mod", required=True)
    ap.add_argument("--tgt-mod", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--channels-src", type=int, default=None)
    ap.add_argument("--channels-tgt", type=int, default=None)
    ap.add_argument("--cal-pairs", default="", help="clean pairs for BN recalibration")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = ck.get("cfg", GeoRBRConfig())
    cfg.prior_ckpt = cfg.prior_ckpt or ""

    vit = None
    try:
        from georbr.prior import build_dinov3
        vit = build_dinov3(cfg)
    except Exception as e:  # noqa: BLE001
        print(f"[eval] prior encoder unavailable: {e}")

    n_ch = {"optical": 3, "map": 3, "infrared": 1, "sar": 1, "dem": 1}
    model = GeoRBR(cfg, channels=(args.channels_src or n_ch[args.src_mod],
                                  args.channels_tgt or n_ch[args.tgt_mod]),
                   vit=vit)
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()

    # recalibrate BN statistics on clean images (matches training-val protocol)
    if args.cal_pairs:
        from train import recalibrate_bn
        from data.dataset import GeoRBRDataset
        with open(args.cal_pairs) as f:
            pairs = [tuple(l.split()[:2]) for l in f if l.strip()]
        cal_ds = GeoRBRDataset(cfg, pairs[:128], args.src_mod, args.tgt_mod,
                               train=False)
        cal_dl = DataLoader(cal_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
        recalibrate_bn(model, cal_dl, cfg, device)

    ds = CachedEvalDataset(cfg, args.eval_cache, args.src_mod, args.tgt_mod)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True)

    acc, n = {}, 0
    with torch.no_grad():
        for batch in tqdm(dl, desc="eval"):
            img_s = batch["img_s"].to(device, non_blocking=True)
            img_t = batch["img_t"].to(device, non_blocking=True)
            p_s = batch["prior_s"].to(device, non_blocking=True)
            p_t = batch["prior_t"].to(device, non_blocking=True)
            flow_gt = batch["flow"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=cfg.amp):
                out = model(img_s, img_t, prior_s=p_s, prior_t=p_t, ret_aux=False)
            m = compute_metrics(out["final"], flow_gt, valid)
            acc = accumulate_metrics(acc, m, img_s.shape[0])
            n += img_s.shape[0]

    res = average_metrics(acc, n)
    print(json.dumps(res, indent=2))
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
