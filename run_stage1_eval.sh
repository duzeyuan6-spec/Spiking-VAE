#!/bin/bash
# Stage 1 evaluation: all 18 models (3 variants x 3 seeds x 2 datasets) with analyze_model.py (no --validate)
cd /mnt/ssd2/dzy/exp_paper && source env.sh
OLDC=/mnt/ssd2/dzy/exp_monotonicity/ckpt; TRDC=/mnt/ssd2/dzy/exp_tradeoff/ckpt; STC=/mnt/ssd2/dzy/exp_stoppable/ckpt; NEW=/mnt/ssd2/dzy/exp_paper/ckpt
ck(){ ds=$1; w=$2; s=$3
  if [ $w = final ] && [ $s = 0 ]; then [ $ds = mnist ] && echo $OLDC/svae_T16.pt || echo $TRDC/svae_fmnist_T16.pt
  elif [ -f $STC/${ds}_${w}_s$s.pt ]; then echo $STC/${ds}_${w}_s$s.pt
  else echo $NEW/${ds}_${w}_s$s.pt; fi; }
queue(){ g=$1; shift
  for n in "$@"; do IFS=_ read ds w s <<< "$n"; s=${s#s}; c=$(ck $ds $w $s)
    echo "$n <- $c" >> logs/eval_ckpt_map.txt
    CUDA_VISIBLE_DEVICES=$g $PY analyze_model.py --ckpt $c --dataset $ds --out results/stage1/$n > logs/eval_$n.log 2>&1
  done; }
mkdir -p results/stage1; : > logs/eval_ckpt_map.txt
queue 1 mnist_final_s0 mnist_linear_s0 mnist_mix_s0 fmnist_final_s0 &
queue 2 mnist_final_s1 mnist_linear_s1 mnist_mix_s1 fmnist_final_s1 &
queue 3 mnist_final_s2 mnist_linear_s2 mnist_mix_s2 fmnist_final_s2 &
queue 4 fmnist_linear_s0 fmnist_mix_s0 fmnist_linear_s1 &
queue 7 fmnist_mix_s1 fmnist_linear_s2 fmnist_mix_s2 &
wait
