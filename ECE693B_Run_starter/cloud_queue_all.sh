#!/usr/bin/env bash
# cloud_queue_all.sh -- every diffusion variant and sampler, on the A100, one job at a time (~12 h, ~800 SU).
#   tmux new -d -s all "bash ~/p452/cloud_queue_all.sh"      (on the instance, from anywhere)
# Progress: ~/p452/runs_queue_all.log. Rerunning resumes: finished training is skipped by its own resume logic,
# and sampled results are cached (runs/eval/v3_val/*.npy), so only missing work is redone.
# Then on the laptop: fetch runs/eval/v3_val/*.json and the run folders, and run results_table.py.
cd ~/p452
PY=.venv/bin/python
log() { echo "== $(date '+%m-%d %H:%M') $*" | tee -a runs_queue_all.log; }
ev() { log "  score $*"; $PY eval_recon.py --methods "$@" >> runs_eval_all.log 2>&1 || log "  FAILED score $*"; }
train() { r=$1; shift; log "train $r $*"; $PY train_ddpm.py --run "$r" "$@" >> "runs_$r.log" 2>&1 || log "  FAILED train $r"; }

log "start"
# 1. Samplers on the three baseline DDPMs (no training). k=32 also gives the mean of 4, 8, 16.
for r in ddpm_envsj_v3 ddpm_bpj_v3 ddpm_envj_v3; do
  ev "ddpm:$r@k=32" "ddpm:$r@eta=1,k=32" "ddpm:$r@eta=0.5" "ddpm:$r@steps=25" "ddpm:$r@steps=100" \
     "ddpm:$r@sampler=heun,steps=18" "ddpm:$r@sampler=heun,steps=18,churn=40"
done

# 2. Retrained variants, most promising first; each scored as soon as it finishes.
VCFG="--param v --schedule cosine --min-snr 5 --cond-drop 0.1"
for c in ENVSj BPj; do
  lc=$(echo $c | tr A-Z a-z)
  train ddpm_${lc}_res_v3 --cond $c --residual reg_${lc}_v3
  ev "ddpm:ddpm_${lc}_res_v3@k=32" "ddpm:ddpm_${lc}_res_v3@eta=1,k=32"
done
for c in ENVSj BPj; do
  lc=$(echo $c | tr A-Z a-z)
  train ddpm_${lc}_vcfg_v3 --cond $c $VCFG
  ev "ddpm:ddpm_${lc}_vcfg_v3@k=32" "ddpm:ddpm_${lc}_vcfg_v3@eta=1,k=32" \
     "ddpm:ddpm_${lc}_vcfg_v3@w=1" "ddpm:ddpm_${lc}_vcfg_v3@w=3"
done
train ddpm_bpj_indi_v3 --cond BPj --param bridge
ev "ddpm:ddpm_bpj_indi_v3@k=32" "ddpm:ddpm_bpj_indi_v3@steps=10" "ddpm:ddpm_bpj_indi_v3@steps=100"
train ddpm_envj_res_v3 --cond ENVj --residual reg_envj_v3
ev "ddpm:ddpm_envj_res_v3@k=32" "ddpm:ddpm_envj_res_v3@eta=1,k=32"
train ddpm_envj_vcfg_v3 --cond ENVj $VCFG
ev "ddpm:ddpm_envj_vcfg_v3@k=32" "ddpm:ddpm_envj_vcfg_v3@eta=1,k=32" "ddpm:ddpm_envj_vcfg_v3@w=1" "ddpm:ddpm_envj_vcfg_v3@w=3"

$PY eval_recon.py --table >> runs_eval_all.log 2>&1
log "done"
