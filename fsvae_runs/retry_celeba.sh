#!/bin/bash
# user-approved 2026-12-11: retry CelebA img_align_celeba.zip from Google Drive every 2 h, at most 24 h (13 tries incl. t=0).
cd /mnt/ssd2/dzy/exp_paper
for i in $(seq 0 12); do
  echo "[$(date '+%F %T')] try $((i+1))/13" >> logs/retry_celeba.log
  PYTHONPATH= PYTHONUNBUFFERED=1 envs/fsvae_official/bin/python fsvae_runs/download_celeba_zip.py > logs/download_celeba_zip_try$((i+1)).log 2>&1
  rc=$?; echo "[$(date '+%F %T')] exit $rc ($(grep -o 'Quota exceeded\|^md5.*\|^ok.*' logs/download_celeba_zip_try$((i+1)).log | head -1))" >> logs/retry_celeba.log
  if [ $rc -eq 0 ]; then
    PYTHONPATH= envs/fsvae_official/bin/python fsvae_runs/download_celeba.py >> logs/retry_celeba.log 2>&1 && { echo SUCCESS >> logs/retry_celeba.log; exit 0; }
    echo "extract/verify failed" >> logs/retry_celeba.log; exit 3
  fi
  rm -f fsvae_runs/data/celeba/img_align_celeba.zip.part
  [ $i -lt 12 ] && sleep 7200
done
echo GAVE_UP >> logs/retry_celeba.log; exit 1
