#!/bin/bash
# Stage 2: official FSVAE, 6 models x 150 epochs (official config), env fsvae_official (torch 1.7.1, official defaults incl. TF32)
# MNIST s0 = reproduction run (IS/AE-FD/FID every epoch, official behaviour); others: metrics only at last epoch.
cd /mnt/ssd2/dzy/exp_paper
PYO=/mnt/ssd2/dzy/exp_paper/envs/fsvae_official/bin/python
run(){ g=$1; ds=$2; cfg=$3; s=$4; met=$5; n=fsvae_${ds}_s${s}
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH= PYTHONUNBUFFERED=1 nohup $PYO run_official_fsvae.py --run_dir fsvae_runs/$n --seed $s --metrics $met \
    -- $n -config NetworkConfigs/$cfg -device 0 > logs/train_$n.log 2>&1 & }
run 1 mnist  MNIST.yaml   0 every
run 1 fmnist FASHION.yaml 2 last
run 2 mnist  MNIST.yaml   1 last
run 2 fmnist FASHION.yaml 0 last
run 3 mnist  MNIST.yaml   2 last
run 3 fmnist FASHION.yaml 1 last
