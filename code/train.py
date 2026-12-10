"""Train GeoRBR for one modality pair.

Optimization (supplementary material): 100 epochs, AdamW (beta1=0.9,
beta2=0.999), initial LR 3e-4, weight decay 1e-4, batch size 8, cosine LR
decay, 5-epoch linear warm-up from 3e-6, gradient clipping at norm 1.0,
automatic mixed precision. Best checkpoint selected by validation AEPE.
Frozen DINOv3 parameters are excluded from the optimizer.

Usage:
    python train.py --dataset dronevehicle --pairs-train train.txt \\
        --pairs-val val.txt --src-mod optical --tgt-mod infrared \\
        --prior-ckpt weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \\
        --out runs/dronevehicle --gpu 0
"""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from georbr.config import GeoRBRConfig
from georbr.losses import geo_rbr_losses
from georbr.metrics import accumulate_metrics, average_metrics, compute_metrics
from georbr.model import GeoRBR
from data.dataset import GeoRBRDataset, CachedEvalDataset


def read_pairs(path):
    with open(path) as f:
        return [tuple(line.split()[:2]) for line in f if line.strip()]


def build_model(cfg, src_mod, tgt_mod, vit=None, ch_src=None, ch_tgt=None, **kw):
    n_ch = {"optical": 3, "map": 3, "infrared": 1, "sar": 1, "dem": 1}
    return GeoRBR(cfg, channels=(ch_src or n_ch[src_mod], ch_tgt or n_ch[tgt_mod]),
                  vit=vit, **kw)


def make_optimizer(cfg, model):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=cfg.lr, betas=cfg.betas,
                             weight_decay=cfg.weight_decay)


def lr_at(epoch, step_in_epoch, steps_per_epoch, cfg):
    if epoch < cfg.warmup_epochs:
        frac = (epoch * steps_per_epoch + step_in_epoch) / max(cfg.warmup_epochs * steps_per_epoch, 1)
        return cfg.warmup_lr + (cfg.lr - cfg.warmup_lr) * frac
    t = (epoch - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def recalibrate_bn(model, loader, cfg, device, max_batches=16):
    """Update BatchNorm running statistics on clean (unaugmented) images.

    The training data includes photometric augmentations that shift
    activation statistics; recalibrating on clean crops before validation
    keeps checkpoint selection consistent with test-time behavior.
    """
    was_training = model.training
    model.train()  # train mode: BN uses/updates batch statistics
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        img_s = batch["img_s"].to(device, non_blocking=True)
        img_t = batch["img_t"].to(device, non_blocking=True)
        p_s = batch["prior_s"].to(device, non_blocking=True)
        p_t = batch["prior_t"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=cfg.amp):
            model(img_s, img_t, prior_s=p_s, prior_t=p_t, ret_aux=False)
    if not was_training:
        model.eval()


@torch.no_grad()
def bn_snapshot(model):
    """Return {name: (running_mean, running_var)} of all BatchNorm layers."""
    import torch.nn as nn
    snap = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            snap[name] = (m.running_mean.clone(), m.running_var.clone())
    return snap


@torch.no_grad()
def bn_restore(model, snap):
    import torch.nn as nn
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and name in snap:
            m.running_mean.copy_(snap[name][0])
            m.running_var.copy_(snap[name][1])


@torch.no_grad()
def evaluate(model, loader, cfg, device):
    model.eval()
    acc = {}
    n = 0
    for batch in tqdm(loader, desc="eval", leave=False):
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
    return average_metrics(acc, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pairs-train", required=True)
    ap.add_argument("--pairs-val", required=True)
    ap.add_argument("--src-mod", required=True)
    ap.add_argument("--tgt-mod", required=True)
    ap.add_argument("--prior-ckpt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1,
                    help="gradient accumulation steps (effective bs = bs*accum)")
    ap.add_argument("--warm-start", default="",
                    help="initialize from a checkpoint's model weights (fresh optimizer)")
    ap.add_argument("--resume", default="")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--no-ssrm", action="store_true")
    ap.add_argument("--lpgm-mode", default="gate", choices=["gate", "add", "none"])
    ap.add_argument("--eval-cache", default="", help="optional cached eval set")
    ap.add_argument("--compile", action="store_true", help="torch.compile branches")
    ap.add_argument("--channels-src", type=int, default=None,
                    help="override native channel count of the source modality")
    ap.add_argument("--channels-tgt", type=int, default=None,
                    help="override native channel count of the target modality")
    ap.add_argument("--arch", default="geo", choices=["geo", "loretta"],
                    help="Stage II: paper HBCM+BDRRM (geo) or LoRetta-style "
                         "affine locator + multi-scale refiner (loretta)")
    ap.add_argument("--lambda-match", type=float, default=None,
                    help="matchability loss weight (loretta arch)")
    ap.add_argument("--lambda-coarse", type=float, default=None,
                    help="direct coarse-warp loss weight (loretta arch)")
    ap.add_argument("--lambda-nce", type=float, default=None,
                    help="local NCE matching loss weight on bridge features")
    ap.add_argument("--lambda-bridge", type=float, default=None)
    ap.add_argument("--lambda-rec", type=float, default=None)
    args = ap.parse_args()

    cfg = GeoRBRConfig()
    if args.epochs:
        cfg.epochs = args.epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.lr = args.lr
    cfg.arch = args.arch
    if args.lambda_match is not None:
        cfg.lambda_match = args.lambda_match
    if args.lambda_coarse is not None:
        cfg.lambda_coarse = args.lambda_coarse
    if args.lambda_nce is not None:
        cfg.lambda_nce = args.lambda_nce
    if args.lambda_bridge is not None:
        cfg.lambda_bridge = args.lambda_bridge
    if args.lambda_rec is not None:
        cfg.lambda_rec = args.lambda_rec
    cfg.prior_ckpt = args.prior_ckpt

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device: {device}, dataset: {args.dataset}")

    # ---- model ----
    vit = None
    if not args.no_prior:
        from georbr.prior import build_dinov3
        vit = build_dinov3(cfg)
    model = build_model(cfg, args.src_mod, args.tgt_mod, vit=vit,
                        ch_src=args.channels_src, ch_tgt=args.channels_tgt,
                        with_prior=not args.no_prior, with_ssrm=not args.no_ssrm,
                        lpgm_mode=args.lpgm_mode)
    model = model.to(device)
    if args.compile:
        model.enable_compile()
    n_train = model.count_trainable()
    print(f"[train] trainable params: {n_train:.1f}M")

    # ---- data ----
    train_ds = GeoRBRDataset(cfg, read_pairs(args.pairs_train),
                             args.src_mod, args.tgt_mod, train=True)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True,
                          drop_last=True, persistent_workers=args.num_workers > 0)
    if args.eval_cache:
        val_ds = CachedEvalDataset(cfg, args.eval_cache, args.src_mod, args.tgt_mod)
    else:
        val_ds = GeoRBRDataset(cfg, read_pairs(args.pairs_val),
                               args.src_mod, args.tgt_mod, train=False)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    # clean calibration set for BatchNorm statistics (no photometric augs)
    cal_ds = GeoRBRDataset(cfg, read_pairs(args.pairs_train)[:128],
                           args.src_mod, args.tgt_mod, train=False)
    cal_dl = DataLoader(cal_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    opt = make_optimizer(cfg, model)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)
    start_epoch, best_aepe, snap = 0, float("inf"), None
    if args.warm_start:
        ck = torch.load(args.warm_start, map_location="cpu")
        model_state = model.state_dict()
        # drop keys whose shape changed (e.g. new modules); strict=False
        # alone still raises on size mismatches
        filtered = {k: v for k, v in ck["model"].items()
                    if k in model_state and model_state[k].shape == v.shape}
        skipped = len(ck["model"]) - len(filtered)
        model.load_state_dict(filtered, strict=False)
        print(f"[train] warm-start from {args.warm_start}: "
              f"{skipped} shape-mismatched keys skipped (fresh init)")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"] + 1
        best_aepe = ck.get("best_aepe", float("inf"))

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.jsonl")
    steps_per_epoch = len(train_dl)

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.time()
        total = 0.0
        comps = {}
        pbar = tqdm(train_dl, desc=f"epoch {epoch+1}/{cfg.epochs}", leave=False)
        for step, batch in enumerate(pbar):
            lr = lr_at(epoch, step, steps_per_epoch, cfg)
            for g in opt.param_groups:
                g["lr"] = lr
            img_s = batch["img_s"].to(device, non_blocking=True)
            img_t = batch["img_t"].to(device, non_blocking=True)
            p_s = batch["prior_s"].to(device, non_blocking=True)
            p_t = batch["prior_t"].to(device, non_blocking=True)
            flow_gt = batch["flow"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=cfg.amp):
                out = model(img_s, img_t, prior_s=p_s, prior_t=p_t)
                loss, c = geo_rbr_losses(cfg, out, flow_gt, valid)

            scaler.scale(loss / args.accum).backward()
            if (step + 1) % args.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            total += loss.item()
            for k, v in c.items():
                comps[k] = comps.get(k, 0.0) + v.item()
            pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{lr:.2e}")

        avg = total / max(steps_per_epoch, 1)
        # Recalibrate BN stats on clean images for the eval, then RESTORE the
        # training running statistics: the eval always uses fresh
        # clean-distribution stats (no stale epoch-0 snapshot) while training
        # statistics evolve on their own trajectory (no feedback loop).
        train_snap = bn_snapshot(model)
        recalibrate_bn(model, cal_dl, cfg, device)
        m = evaluate(model, val_dl, cfg, device)
        bn_restore(model, train_snap)
        model.train()
        state = {"epoch": epoch, "loss": avg,
                 **{k: v / max(steps_per_epoch, 1) for k, v in comps.items()},
                 "val": m, "time_s": time.time() - t0}
        with open(log_path, "a") as f:
            f.write(json.dumps(state) + "\n")
        print(f"[epoch {epoch}] loss={avg:.3f} val={m} ({state['time_s']:.0f}s)")

        if m["AEPE"] < best_aepe:
            best_aepe = m["AEPE"]
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch,
                        "best_aepe": best_aepe, "cfg": cfg},
                       os.path.join(args.out, "best.pth"))
            print(f"[epoch {epoch}] new best AEPE {best_aepe:.3f} saved")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch,
                    "best_aepe": best_aepe, "cfg": cfg},
                   os.path.join(args.out, "last.pth"))


if __name__ == "__main__":
    main()
