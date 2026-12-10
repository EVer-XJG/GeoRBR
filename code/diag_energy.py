"""Per-level bridge-feature energy diagnostics (collapse check).

For a checkpoint, on the PIE val cache:
  * mean ||B_l||^2 over spatial positions (raw, no normalize -> no inf)
  * fraction of positions with ||B_l|| < 1e-3 (near-zero = collapsed)
  * same for Z_l and Zhat_l (conditioned features / reconstruction)
  * raw dot-product positive similarity (no normalization)

Usage:
    python3 diag_energy.py --ckpt runs/pie_faithful/best.pth
"""

import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from georbr.config import GeoRBRConfig
from georbr.model import GeoRBR
from data.dataset import CachedEvalDataset

VAL_CACHE = "../data/caches/pie_val"
PAIRS_TRAIN = "../data/splits/pie_train.txt"
SRC, TGT = "optical", "sar"
BS = 8


def read_pairs(path):
    with open(path) as f:
        return [tuple(line.split()[:2]) for line in f if line.strip()]


@torch.no_grad()
def energy_probe(model, dl, device, amp):
    """Return per-level dicts: b_norm2, b_zero_frac, z_norm2, zhat_norm2,
    raw pos dot."""
    levels = model.cfg.num_levels
    acc = [{"b2": 0.0, "bz": 0.0, "z2": 0.0, "h2": 0.0, "dot": 0.0,
            "n": 0} for _ in range(levels)]
    for batch in tqdm(dl, desc="energy", leave=False):
        img_s = batch["img_s"].to(device, non_blocking=True)
        img_t = batch["img_t"].to(device, non_blocking=True)
        p_s = batch["prior_s"].to(device, non_blocking=True)
        p_t = batch["prior_t"].to(device, non_blocking=True)
        flow_gt = batch["flow"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            out = model(img_s, img_t, prior_s=p_s, prior_t=p_t, ret_aux=True)
        from georbr.warp import resize_flow, warp_backward
        zhats, _ = model.branch_s.ssrm(out["z_s"], ret_loss=False)
        for l in range(levels):
            bs = out["bridges_s"][l].float()
            bt = out["bridges_t"][l].float()
            z = out["z_s"][l].float()
            zh = zhats[l].float()
            B, C, H, W = bs.shape
            b2 = bs.pow(2).sum(1).mean().item()
            bz = (bs.pow(2).sum(1) < 1e-6).float().mean().item()
            z2 = z.pow(2).sum(1).mean().item()
            h2 = zh.pow(2).sum(1).mean().item()
            # raw dot similarity under GT warp
            f_l = resize_flow(flow_gt, (H, W)).float()
            v = F.interpolate(valid[:, None].float(), size=(H, W),
                              mode="nearest")[:, 0] > 0.5
            bt_w = warp_backward(bt, f_l)
            dot = ((bs * bt_w).sum(1) * v).sum().item() / v.sum().clamp(min=1).item()
            a = acc[l]
            a["b2"] += b2 * B
            a["bz"] += bz * B
            a["z2"] += z2 * B
            a["h2"] += h2 * B
            a["dot"] += dot * B
            a["n"] += B
    return acc


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    ckpt = sys.argv[sys.argv.index("--ckpt") + 1]
    device = torch.device("cuda")
    ck = torch.load(ckpt, map_location="cpu")
    cfg = ck.get("cfg", GeoRBRConfig())
    cfg.prior_ckpt = cfg.prior_ckpt or "../weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    from georbr.prior import build_dinov3
    vit = build_dinov3(cfg)
    model = GeoRBR(cfg, channels=(3, 1), vit=vit)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print(f"[energy] ckpt={ckpt} epoch={ck.get('epoch')} "
          f"missing={len(missing)} unexpected={len(unexpected)}")
    model = model.to(device).eval()

    from train import recalibrate_bn
    from data.dataset import GeoRBRDataset
    pairs = read_pairs(PAIRS_TRAIN)
    cal_ds = GeoRBRDataset(cfg, pairs[:128], SRC, TGT, train=False)
    cal_dl = DataLoader(cal_ds, batch_size=BS, shuffle=False, num_workers=4)
    recalibrate_bn(model, cal_dl, cfg, device)

    ds = CachedEvalDataset(cfg, VAL_CACHE, SRC, TGT)
    dl = DataLoader(ds, batch_size=BS, shuffle=False, num_workers=4)
    acc = energy_probe(model, dl, device, cfg.amp)
    print(f"[energy] per-level (L1 finest .. L{len(acc)} coarsest):")
    for l, a in enumerate(acc):
        n = max(a["n"], 1)
        print(f"  L{l+1}: mean||B||2={a['b2']/n:.5f} zero_frac={a['bz']/n:.4f} "
              f"mean||Z||2={a['z2']/n:.5f} mean||Zhat||2={a['h2']/n:.5f} "
              f"raw_pos_dot={a['dot']/n:.4f}")


if __name__ == "__main__":
    main()
