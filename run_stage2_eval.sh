#!/bin/bash
# Stage 2 evaluation: 6 official FSVAE models (last-epoch checkpoint.pth) with analyze_model.py --kind fsvae, same PROTOCOL as stage 1.
# Runs in $PY (torch 2.5.1, FP32 matmul; truncation check passes there). GPUs 1,2,3 checked idle 2026-12-11.
cd /mnt/ssd2/dzy/exp_paper && source env.sh
queue(){ g=$1; shift
  for n in "$@"; do ds=${n#fsvae_}; ds=${ds%_s*}
    CUDA_VISIBLE_DEVICES=$g PYTHONUNBUFFERED=1 $PY analyze_model.py --kind fsvae --ckpt fsvae_runs/$n/checkpoint/$n/checkpoint.pth \
      --dataset $ds --out results/stage2/$n > logs/eval_$n.log 2>&1
  done; }
queue 1 fsvae_mnist_s0 fsvae_fmnist_s0 &
queue 2 fsvae_mnist_s1 fsvae_fmnist_s1 &
queue 3 fsvae_mnist_s2 fsvae_fmnist_s2 &
wait
