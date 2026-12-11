#!/bin/bash
# Stage 3 option A (user-approved 2026-12-11; pre-registered results/stage3/PLAN.md §7, commit f021ecf).
# Waits for the CelebA download (fsvae_runs/retry_celeba.sh) to succeed, then evaluates the official pretrained CelebA model.
cd /mnt/ssd2/dzy/exp_paper; L=logs/stage3_A.log; R=fsvae_runs/fsvae_celeba_demo; OUT=results/stage3/fsvae_celeba_demo
PYO=/mnt/ssd2/dzy/exp_paper/envs/fsvae_official/bin/python; source env.sh
say(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
until grep -q "SUCCESS\|GAVE_UP\|failed" logs/retry_celeba.log 2>/dev/null; do sleep 60; done
grep -q SUCCESS logs/retry_celeba.log || { say "download did not succeed -> stop"; exit 1; }
say "download ok: $(du -sh fsvae_runs/data/celeba | cut -f1), $(ls fsvae_runs/data/celeba/img_align_celeba | wc -l) images"
idle(){ nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2<500 && $3<10 {print $1}' | grep -v -E '^(0|4|5|6|7)$' ; }
until [ $(idle | wc -l) -ge 1 ]; do say "no idle GPU among 1-3, waiting"; sleep 300; done
G=$(idle | head -1); G2=$(idle | sed -n 2p); G2=${G2:-$G}; say "nvidia-smi: idle GPUs $(idle | tr '\n' ' ') -> using GPU $G (and $G2)"
# 1) reproduction: recon (official test loader) + IS/AE-FD/FID
say "recon on GPU $G"; CUDA_VISIBLE_DEVICES=$G PYTHONPATH= $PYO eval_official_recon.py --run_dir $R --seed 12345 > logs/stage3_recon.log 2>&1 || { say "recon failed"; exit 2; }
rec=$(python3 -c "import json;print(json.load(open('$R/recon_posthoc.json'))['recon_batch_mean'])"); say "recon = $rec (range 0.0459-0.0561)"
python3 -c "import sys; r=$rec; sys.exit(0 if 0.0459<=r<=0.0561 else 1)" || { say "recon OUT OF RANGE -> reproduction failed, stop (PLAN §7)"; exit 3; }
say "metrics (main IS 256x10 on GPU $G; demo IS 64x40 on GPU $G2)"
CUDA_VISIBLE_DEVICES=$G PYTHONPATH= $PYO eval_official_metrics.py --run_dir $R --seed 12345 > logs/stage3_metrics.log 2>&1 &
CUDA_VISIBLE_DEVICES=$G2 PYTHONPATH= $PYO eval_official_metrics.py --run_dir $R --seed 12345 --is_bs 64 --is_times 40 --tag _demoIS > logs/stage3_metrics_demoIS.log 2>&1 &
wait; say "metrics: $(grep -h '^IS\|^AE-FD\|^FID' logs/stage3_metrics.log | tr '\n' ' ') | demoIS: $(grep -h '^IS' logs/stage3_metrics_demoIS.log)"
# 2) P1-P4 analysis (same PROTOCOL), then CPU supplements
say "analyze_model on GPU $G"; CUDA_VISIBLE_DEVICES=$G PYTHONUNBUFFERED=1 $PY analyze_model.py --kind fsvae --dataset celeba \
   --ckpt $R/checkpoint/fsvae_celeba_demo/checkpoint.pth --out $OUT > logs/eval_fsvae_celeba_demo.log 2>&1 || { say "analyze failed"; exit 4; }
say "analyze: $(grep '\] done' logs/eval_fsvae_celeba_demo.log)"
for s in ltt_supplement ltt_fixed explain_p2; do $PY $s.py --stage3 > logs/stage3_$s.log 2>&1 || { say "$s failed"; exit 5; }; say "$s done"; done
say "ALL DONE"
