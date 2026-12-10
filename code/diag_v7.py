"""Phase 0 diagnostics for the v7 checkpoint (paper-faithful code state).

1. Loads best_v7_final.pth (strict=False) and reports key mismatches so we
   know exactly which architecture trained v7.
2. AEPE/CMR of the FINAL flow on the PIE val cache (sanity: ~18.6).
3. AEPE of the HBCM-only initial field F0 on the val cache (init quality).
4. AEPE of the FINAL flow on a 200-pair training subset with deterministic
   perturbations (underfitting check: if train AEPE is far from the paper's
   test 3.24, the model cannot even fit the training distribution).
5. Bridge-representation fingerprint on the val cache (Table 11 of the
   supplement): Pos. sim, Rand. neg., Hard neg., Top-1 within a local
   window at pyramid level 1.

Usage (on server, cwd=code):
    CUDA_VISIBLE_DEVICES=0 python3 diag_v7.py
"""

import os
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from georbr.config import GeoRBRConfig
from georbr.metrics import accumulate_metrics, average_metrics, compute_metrics
from georbr.model import GeoRBR
from data.dataset import GeoRBRDataset, CachedEvalDataset

CKPT = "runs/pie/best_v7_final.pth"  # override with --ckpt <path>
VAL_CACHE = "../data/caches/pie_val"
PAIRS_TRAIN = "../data/splits/pie_train.txt"
SRC, TGT = "optical", "sar"
BS = 8
TRAIN_SUBSET = 200


def read_pairs(path):
    with open(path) as f:
        return [tuple(line.split()[:2]) for line in f if line.strip()]


def run_metrics(model, dl, device, amp, tag):
    acc, n = {}, 0
    with torch.no_grad():
        for batch in tqdm(dl, desc=tag, leave=False):
            img_s = batch["img_s"].to(device, non_blocking=True)
            img_t = batch["img_t"].to(device, non_blocking=True)
            p_s = batch["prior_s"].to(device, non_blocking=True)
            p_t = batch["prior_t"].to(device, non_blocking=True)
            flow_gt = batch["flow"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp):
                out = model(img_s, img_t, prior_s=p_s, prior_t=p_t,
                            ret_aux=True)
            m = compute_metrics(out["final"], flow_gt, valid)
            acc = accumulate_metrics(acc, m, img_s.shape[0])
            n += img_s.shape[0]
    return average_metrics(acc, n)


@torch.no_grad()
def hbcm_only_metrics(model, dl, device, amp):
    """F0 only: forward the branches, take out['f0'] before BDRRM."""
    acc, n = {}, 0
    with torch.no_grad():
        for batch in tqdm(dl, desc="f0", leave=False):
            img_s = batch["img_s"].to(device, non_blocking=True)
            img_t = batch["img_t"].to(device, non_blocking=True)
            p_s = batch["prior_s"].to(device, non_blocking=True)
            p_t = batch["prior_t"].to(device, non_blocking=True)
            flow_gt = batch["flow"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp):
                out = model(img_s, img_t, prior_s=p_s, prior_t=p_t,
                            ret_aux=False)
            m = compute_metrics(out["f0"], flow_gt, valid)
            acc = accumulate_metrics(acc, m, img_s.shape[0])
            n += img_s.shape[0]
    return average_metrics(acc, n)


def local_correlation_f32(bs: torch.Tensor, bt: torch.Tensor, pos: torch.Tensor,
                          radius: int) -> torch.Tensor:
    """fp32 chunked window correlation (diag-safe; no half casts)."""
    import torch.nn.functional as F
    B, C, H, W = bs.shape
    offsets = torch.arange(-radius, radius + 1, device=bs.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    deltas = torch.stack([dx, dy], dim=-1).float().reshape(-1, 2)
    Nd = deltas.shape[0]
    pos = pos.detach()
    bs_n = F.normalize(bs, p=2, dim=1, eps=1e-8)
    chunk = max(Nd // 9, 1)
    out = torch.empty(B, Nd, H, W, device=bs.device)
    for i in range(0, Nd, chunk):
        n = min(chunk, Nd - i)
        pos_all = pos.unsqueeze(3) + deltas[i:i + n].view(1, 1, 1, n, 2)
        pos_all = pos_all.reshape(B, H * W * n, 2)
        gx_n = 2.0 * (pos_all[..., 0] + 0.5) / W - 1.0
        gy_n = 2.0 * (pos_all[..., 1] + 0.5) / H - 1.0
        grid = torch.stack([gx_n, gy_n], dim=-1).reshape(B, H * W * n, 1, 2)
        sample = F.grid_sample(bt, grid, mode="bilinear", padding_mode="zeros",
                               align_corners=False)  # (B, C, H*W*n, 1)
        sample = sample.reshape(B, C, n, H, W)
        out[:, i:i + n] = (bs_n.unsqueeze(2) * sample).sum(dim=1)
    return torch.nan_to_num(out, nan=0.0)


@torch.no_grad()
def bridge_fingerprint(model, dl, device, amp, level=0, win=8):
    """Table 11 metrics at pyramid level `level` (0 = finest, 1/4 res).

    Pos. sim: mean cosine(Bs(x), W(Bt, F*)(x)) over valid pixels.
    Rand. neg.: cosine against a random target position per pixel.
    Hard neg.: max cosine in the local +/-win window excluding the GT cell.
    Top-1: fraction of valid pixels whose GT correspondence is the argmax
    within the +/-win window.

    The local window correlations use the same chunked local_correlation
    primitive as HBCM (memory-safe under fp16).
    """
    import torch.nn.functional as F

    from georbr.warp import resize_flow, warp_backward

    off = torch.arange(-win, win + 1, device=device)
    dy, dx = torch.meshgrid(off, off, indexing="ij")
    D = (2 * win + 1) ** 2
    center_idx = (D - 1) // 2

    tot_pos = tot_rand = tot_hard = tot_top1 = tot_margin = 0.0
    n_pix = 0
    for batch in tqdm(dl, desc="fingerprint", leave=False):
        img_s = batch["img_s"].to(device, non_blocking=True)
        img_t = batch["img_t"].to(device, non_blocking=True)
        p_s = batch["prior_s"].to(device, non_blocking=True)
        p_t = batch["prior_t"].to(device, non_blocking=True)
        flow_gt = batch["flow"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            out = model(img_s, img_t, prior_s=p_s, prior_t=p_t, ret_aux=True)
        # fp32: fp16 normalize/grid_sample can produce inf artifacts on
        # small-norm vectors (fp16 eps rounding); metrics run in fp32
        bs = F.normalize(out["bridges_s"][level].float(), p=2, dim=1,
                         eps=1e-8)
        bt = F.normalize(out["bridges_t"][level].float(), p=2, dim=1,
                         eps=1e-8)
        B, C, H, W = bs.shape
        f_l = resize_flow(flow_gt, (H, W)).to(bs.dtype)
        v = (F.interpolate(valid[:, None].float(), size=(H, W),
                           mode="nearest")[:, 0] > 0.5)
        bt_w = warp_backward(bt, f_l)

        # grid of source positions and their GT target positions
        gy, gx = torch.meshgrid(torch.arange(H, device=device),
                                torch.arange(W, device=device), indexing="ij")
        base = torch.stack([gx, gy], dim=-1).to(bs.dtype)  # (H, W, 2)
        gt_pos = base + f_l.permute(0, 2, 3, 1)  # (B, H, W, 2)

        pos_sim = (bs * bt_w).sum(dim=1)  # (B, H, W)

        # rand neg: one random target position per pixel (cheap)
        rand_pos = base + torch.randint(-H // 2, H // 2, (B, H, W, 2),
                                        device=device).to(bs.dtype)
        gx_n = 2.0 * (rand_pos[..., 0] + 0.5) / W - 1.0
        gy_n = 2.0 * (rand_pos[..., 1] + 0.5) / H - 1.0
        bt_rand = F.grid_sample(bt, torch.stack([gx_n, gy_n], -1),
                                align_corners=False)
        rand_sim = (bs * bt_rand).sum(dim=1)

        # hard neg + top-1: window correlations in fp32 (diag-safe)
        corr = local_correlation_f32(bs, bt, gt_pos, win)  # (B, D, H, W)
        center_mask = torch.zeros(D, device=device, dtype=torch.bool)
        center_mask[center_idx] = True
        corr_no_gt = corr.masked_fill(
            center_mask.view(1, D, 1, 1),
            torch.tensor(-10.0, dtype=corr.dtype, device=corr.device))
        hard = corr_no_gt.max(dim=1).values  # (B, H, W)
        top1_ok = (corr.argmax(dim=1) == center_idx)

        m = v
        tot_pos += (pos_sim * m).sum().item()
        tot_rand += (rand_sim * m).sum().item()
        tot_hard += (hard * m).sum().item()
        tot_top1 += (top1_ok & m).sum().item()
        tot_margin += ((pos_sim - hard) * m).sum().item()
        n_pix += m.sum().item()

    n = max(n_pix, 1)
    return {"pos": tot_pos / n, "rand_neg": tot_rand / n,
            "hard_neg": tot_hard / n, "margin": tot_margin / n,
            "top1": 100.0 * tot_top1 / n}


@torch.no_grad()
def chain_fingerprint(model, dl, device, amp, level=0, win=8):
    """pos-sim / top-1 for the discrimination chain X (raw FPN), Z
    (post-LPGM+LN), P (prior maps) at `level`."""
    import torch.nn.functional as F

    from georbr.warp import resize_flow

    off = torch.arange(-win, win + 1, device=device)
    D = (2 * win + 1) ** 2
    center_idx = (D - 1) // 2

    def feat_fp(fs, ft, flow_gt, valid):
        fs = F.normalize(fs.float(), p=2, dim=1, eps=1e-8)
        ft = F.normalize(ft.float(), p=2, dim=1, eps=1e-8)
        f_l = resize_flow(flow_gt, fs.shape[-2:]).to(fs.dtype)
        v = (F.interpolate(valid[:, None].float(), size=fs.shape[-2:],
                           mode="nearest")[:, 0] > 0.5)
        from georbr.warp import warp_backward
        pos_sim = (fs * warp_backward(ft, f_l)).sum(dim=1)
        B, C, H, W = fs.shape
        gy, gx = torch.meshgrid(torch.arange(H, device=device),
                                torch.arange(W, device=device), indexing="ij")
        base = torch.stack([gx, gy], dim=-1).to(fs.dtype)
        gt_pos = base.unsqueeze(0) + f_l.permute(0, 2, 3, 1)
        corr = local_correlation_f32(fs, ft, gt_pos, win)
        top1 = (corr.argmax(dim=1) == center_idx)
        n = v.sum().clamp(min=1)
        return ((pos_sim * v).sum() / n).item(), \
               (100.0 * (top1 & v).sum() / n).item()

    acc = {"X": [], "Z": [], "P": []}
    for batch in tqdm(dl, desc="chain", leave=False):
        img_s = batch["img_s"].to(device, non_blocking=True)
        img_t = batch["img_t"].to(device, non_blocking=True)
        p_s = batch["prior_s"].to(device, non_blocking=True)
        p_t = batch["prior_t"].to(device, non_blocking=True)
        flow_gt = batch["flow"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            out = model(img_s, img_t, prior_s=p_s, prior_t=p_t, ret_aux=True)
            xs = model.branch_s.encoder(img_s)
            xt = model.branch_t.encoder(img_t)
            pri_s = model._priors(p_s, model.cfg.feature_sizes)
            pri_t = model._priors(p_t, model.cfg.feature_sizes)
        for k, fs, ft in (("X", xs[level], xt[level]),
                          ("Z", out["z_s"][level], out["z_t"][level]),
                          ("P", pri_s[level], pri_t[level])):
            pos, top1 = feat_fp(fs, ft, flow_gt, valid)
            acc[k].append((pos, top1))
    return {k: (sum(p for p, _ in v) / len(v), sum(t for _, t in v) / len(v))
            for k, v in acc.items()}


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    fp_only = "--fp-only" in sys.argv
    ckpt = CKPT
    if "--ckpt" in sys.argv:
        ckpt = sys.argv[sys.argv.index("--ckpt") + 1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[diag] device={device} fp_only={fp_only} ckpt={ckpt}")

    ck = torch.load(ckpt, map_location="cpu")
    cfg = ck.get("cfg", GeoRBRConfig())
    cfg.prior_ckpt = cfg.prior_ckpt or "../weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"

    from georbr.prior import build_dinov3
    vit = build_dinov3(cfg)
    n_ch = {"optical": 3, "sar": 1}
    model = GeoRBR(cfg, channels=(n_ch[SRC], n_ch[TGT]), vit=vit)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print(f"[diag] ckpt epoch={ck.get('epoch')} best_aepe={ck.get('best_aepe')}")
    print(f"[diag] missing={missing}")
    print(f"[diag] unexpected={unexpected}")
    model = model.to(device).eval()

    # BN recalibration on clean train pairs (matches eval protocol)
    from train import recalibrate_bn
    pairs = read_pairs(PAIRS_TRAIN)
    cal_ds = GeoRBRDataset(cfg, pairs[:128], SRC, TGT, train=False)
    cal_dl = DataLoader(cal_ds, batch_size=BS, shuffle=False,
                        num_workers=4, pin_memory=True)
    print("[diag] BN recalibration on clean calibration set ...")
    recalibrate_bn(model, cal_dl, cfg, device)

    val_ds = CachedEvalDataset(cfg, VAL_CACHE, SRC, TGT)
    val_dl = DataLoader(val_ds, batch_size=BS, shuffle=False,
                        num_workers=4, pin_memory=True)

    if fp_only:
        print("[diag] F0 (HBCM-only) on val cache ...")
        print("  val f0   :", hbcm_only_metrics(model, val_dl, device, cfg.amp))
    else:
        print("[diag] FINAL flow on val cache ...")
        print("  val final:", run_metrics(model, val_dl, device, cfg.amp, "val"))
        print("[diag] F0 (HBCM-only) on val cache ...")
        print("  val f0   :", hbcm_only_metrics(model, val_dl, device, cfg.amp))

        print(f"[diag] FINAL flow on {TRAIN_SUBSET} train pairs (fixed perturbs) ...")
        tr_ds = GeoRBRDataset(cfg, pairs[:TRAIN_SUBSET], SRC, TGT, train=False)
        tr_dl = DataLoader(tr_ds, batch_size=BS, shuffle=False,
                           num_workers=4, pin_memory=True)
        print("  train    :", run_metrics(model, tr_dl, device, cfg.amp, "train"))

    # levels 1 (finest) and 4 (coarsest, where the global HBCM match runs)
    for lv, win in ((0, 8), (3, 4)):
        print(f"[diag] bridge fingerprint at level {lv+1} (Table 11) ...")
        print(f"  fpB L{lv+1}  :",
              bridge_fingerprint(model, val_dl, device, cfg.amp,
                                 level=lv, win=win))

    # discrimination chain: X (FPN, pre-gate), Z (post-LPGM), P (priors).
    # Paper Table 11: Visual X pos 0.23 / top-1 41.2 -> LPGM pos 0.42 ->
    # bridge B pos 0.63 / top-1 84.2. If OUR X is already ~0 top-1 the
    # problem is upstream of the bridge machinery.
    print("[diag] discrimination chain at level 1 (X / Z / P) ...")
    print("  chain     :",
          chain_fingerprint(model, val_dl, device, cfg.amp))


if __name__ == "__main__":
    main()
