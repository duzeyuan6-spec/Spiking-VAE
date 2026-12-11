# post-hoc IS/AE-FD/FID (official metric code, map_location fix only); seed 12345; GPUs checked idle 2026-12-11
cd /mnt/ssd2/dzy/exp_paper; PYO=/mnt/ssd2/dzy/exp_paper/envs/fsvae_official/bin/python
for x in "1 fmnist_s0" "2 fmnist_s1" "3 fmnist_s2" "4 mnist_s0"; do set -- $x
  CUDA_VISIBLE_DEVICES=$1 PYTHONPATH= PYTHONUNBUFFERED=1 $PYO eval_official_metrics.py --run_dir fsvae_runs/fsvae_$2 --seed 12345 > logs/posthoc_metrics_$2.log 2>&1 &
done; wait
