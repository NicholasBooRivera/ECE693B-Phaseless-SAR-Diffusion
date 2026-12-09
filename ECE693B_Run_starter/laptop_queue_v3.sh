#!/usr/bin/env bash
# laptop_queue_v3.sh -- plan step A on data v3, one GPU job at a time (12 GB laptop GPU).
#   bash laptop_queue_v3.sh        (from ECE693B_Run_starter/, in Git Bash)
# Rerunning resumes: finished runs are skipped by their own resume logic, scoring is cheap.
set -e
cd "$(dirname "$0")"
PY=../.venv/Scripts/python.exe
log() { echo "== $(date +%H:%M) $*"; }

log "baselines with the A0 detector (det_bp_v3a)"
$PY eval_recon.py --methods oracle mean shuffle input:BPj input:ENVj input:BPT > logs/runs_eval_v3_baselines.log 2>&1

for c in BPj ENVj ENVSj; do
  r=reg_$(echo $c | tr A-Z a-z)_v3
  log "regression $r"
  $PY train_regress.py --run $r --cond $c --steps 8000 > logs/runs_$r.log 2>&1
  $PY eval_recon.py --methods reg:$r >> logs/runs_eval_v3_reg.log 2>&1
done

for c in BPj ENVj; do
  r=det_$(echo $c | tr A-Z a-z)_v3a
  log "detector trained on $c ($r)"
  $PY detector.py --run $r --input $c --labels apparent --steps 6000 --eval-channels $c > logs/runs_$r.log 2>&1
done
log "done"
$PY eval_recon.py --table
