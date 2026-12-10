#!/bin/bash
# Sequential training queue for GeoRBR (GPU 0).
# Each run: 100 epochs, bs 8, paper protocol. Logs: ../logs/train_<ds>.log
set -u
cd "$(dirname "$0")"
CKPT="../weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"

run() {
  local name="$1"; shift
  echo "[$(date +%T)] starting $name" | tee -a "../logs/queue.log"
  CUDA_VISIBLE_DEVICES=0 python3 train.py "$@" --prior-ckpt "$CKPT" --gpu 0 \
    > "../logs/train_${name}.log" 2>&1
  echo "[$(date +%T)] $name done rc=$?" | tee -a "../logs/queue.log"
}

run mapdata \
  --dataset mapdata \
  --pairs-train ../data/splits/mapdata_train.txt \
  --pairs-val ../data/splits/mapdata_val.txt \
  --src-mod optical --tgt-mod map \
  --eval-cache ../data/caches/mapdata_val --out runs/mapdata

run demopt \
  --dataset demopt \
  --pairs-train ../data/splits/demopt_train.txt \
  --pairs-val ../data/splits/demopt_val.txt \
  --src-mod optical --tgt-mod dem --channels-src 1 \
  --eval-cache ../data/caches/demopt_val --out runs/demopt

run dronevehicle \
  --dataset dronevehicle \
  --pairs-train ../data/splits/dronevehicle_train.txt \
  --pairs-val ../data/splits/dronevehicle_val.txt \
  --src-mod optical --tgt-mod infrared \
  --eval-cache ../data/caches/dv_val --out runs/dronevehicle

echo "[$(date +%T)] ALL DONE" | tee -a "../logs/queue.log"
