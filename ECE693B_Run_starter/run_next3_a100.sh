#!/usr/bin/env bash
# Next three experiments on the A100 (about 3 hours, mostly the two 50k-step trainings).
# Needs the FULL training data: data_bp_v3/ (all 40 shards) and data_bp_v3_test/ inside rw_work/.
#
#   cd ~/rw_work
#   nohup bash run_next3_a100.sh > next3.log 2>&1 &      # keeps running if the web shell disconnects
#   tail -f next3.log                                     # watch; Ctrl+C stops watching, not the job
#
# Rerunning is safe: training resumes from runs/<name>/ckpt.pt, and finished steps are skipped.
# Result: next3_results.zip (tables, plots, logs, training curves). Send that back.
set -euo pipefail
cd "$(dirname "$0")"
export P452_DATA=v3
PY=python3

$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"
$PY -m pip install -q h5py scipy matplotlib 2>/dev/null || $PY -m pip install -q --break-system-packages h5py scipy matplotlib

n=$(ls data_bp_v3/p452_bp_shard*.h5 2>/dev/null | wc -l)
[ "$n" -ge 40 ] || { echo "data_bp_v3 has $n shards, need 40: unzip both ECE693B_Run_v3_part*.zip here first"; exit 1; }

echo "== 0/4 cache from the full data (train 19,500 / val 500 / test 1,000)"
if [ ! -f cache_v3/.full ]; then
  $PY prep_cache.py && $PY prep_apparent.py && touch cache_v3/.full
fi

OLD="ddpm_envsj_v3@eta=1,k=32"
echo "== 1/4 cross-range offset check (data + existing envelope-stack samples)"
$PY offset_check.py --ddpm "$OLD" 2>&1 | tee offset_check.txt

echo "== 2/4 combined input: envelope stack + coherent image -> full image BP"
$PY train_ddpm.py --run ddpm_envsjbpj_v3 --cond "ENVSj+BPj" --target BP --steps 50000 --eval-every 5000

echo "== 3/4 target-only: envelope stack -> clutter-free target image BPT"
$PY train_ddpm.py --run ddpm_envsj_bpt_v3 --cond ENVSj --target BPT --steps 50000 --eval-every 5000

echo "== 4/4 sample (500 x 32) and score all three at equal false alarms"
NEW1="ddpm_envsjbpj_v3@eta=1,k=32"; NEW2="ddpm_envsj_bpt_v3@eta=1,k=32"
$PY eval_recon.py --methods "ddpm:$NEW1" "ddpm:$NEW2" 2>&1 | tee log_eval_next3.txt
$PY scr_breakdown.py --ddpm "$OLD" "$NEW1" "$NEW2" --equal-fa 2>&1 | tee scr_next3.txt
$PY xr_check.py --ddpm "$OLD" "$NEW1" "$NEW2" --equal-fa 2>&1 | tee xr_next3.txt
$PY offset_check.py --ddpm "$OLD" "$NEW1" "$NEW2" 2>&1 | tee offset_next3.txt
$PY results_table.py > table_next3.txt 2>&1 || true

zip -qr next3_results.zip offset_check.txt offset_next3.txt scr_next3.txt xr_next3.txt log_eval_next3.txt table_next3.txt \
  results/scr_breakdown_v3_val_eqfa.* results/xr_check_v3_val_eqfa.* \
  runs/eval/v3_val/ddpm_ddpm_envsjbpj_v3* runs/eval/v3_val/ddpm_ddpm_envsj_bpt_v3* \
  runs/ddpm_envsjbpj_v3/*.csv runs/ddpm_envsjbpj_v3/*.json runs/ddpm_envsjbpj_v3/samples_0050000.png \
  runs/ddpm_envsj_bpt_v3/*.csv runs/ddpm_envsj_bpt_v3/*.json runs/ddpm_envsj_bpt_v3/samples_0050000.png \
  -x "*.npy"
echo "done -> $(pwd)/next3_results.zip  (send this back)"
