#!/bin/bash
# Stage 1: train the 10 missing models (GPU 1,2,3 checked idle with nvidia-smi, 2026-12-09).
# train_stoppable.py is an unchanged copy of ~/exp_stoppable/train_stoppable.py (sha256 d90205f4...).
# Naming: baseline = --weights final (identical to the original loss).
cd /mnt/ssd2/dzy/exp_paper && source env.sh
run(){ g=$1; ds=$2; w=$3; s=$4; n=${ds}_${w}_s${s}
  CUDA_VISIBLE_DEVICES=$g nohup $PY train_stoppable.py --dataset $ds --weights $w --seed $s --out ckpt/$n.pt > logs/train_$n.log 2>&1 & }
run 1 mnist final 2;  run 1 mnist linear 1;  run 1 mnist linear 2;  run 1 mnist mix 1
run 2 mnist mix 2;    run 2 fmnist final 2;  run 2 fmnist linear 1
run 3 fmnist linear 2; run 3 fmnist mix 1;  run 3 fmnist mix 2
