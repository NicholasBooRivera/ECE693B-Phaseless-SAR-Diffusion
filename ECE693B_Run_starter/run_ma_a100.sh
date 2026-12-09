#!/usr/bin/env bash
# Two-direction (multi-aspect) model on the A100: build the v4ma cache, train ddpm_envsj2_v4ma with the same
# recipe as the best phaseless model (ddpm_envsj_v3: eps, linear schedule, 50k steps, batch 64, base 64),
# score it in simulation against one direction and late fusion, then run it blind on the real Nov 16 pairs.
# About 2 h: cache ~10 min, training ~80 min, sampling + scoring ~25 min.
#
# Needs in ~/rw_work:  data_bp_v4ma/ (40 shards) and data_bp_v4ma_test/ (2 shards) from launch_v4ma.bat,
#                      runs/ddpm_envsj_v3 and runs/det_bp_v3a (already there), and
#                      real_scans_nov16/ with the 8 Nov 16 *_raw.npz of the four N/W pairs.
#   cd ~/rw_work && nohup bash run_ma_a100.sh > ma.log 2>&1 &   ;   tail -f ma.log
# Rerunning is safe: the cache is kept, training resumes from its checkpoint, cached samples are reused.
set -euo pipefail
cd "$(dirname "$0")"
export P452_DATA=v4ma
PY=python3
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"
$PY -m pip install -q h5py scipy matplotlib 2>/dev/null || $PY -m pip install -q --break-system-packages h5py scipy matplotlib

n=$(ls data_bp_v4ma/p452_bp_shard*.h5 2>/dev/null | wc -l); m=$(ls data_bp_v4ma_test/p452_bp_shard*.h5 2>/dev/null | wc -l)
[ "$n" -ge 40 ] && [ "$m" -ge 2 ] || { echo "need 40 shards in data_bp_v4ma (have $n) and 2 in data_bp_v4ma_test (have $m)"; exit 1; }
for r in ddpm_envsj_v3 det_bp_v3a; do [ -f runs/$r/config.json ] || { echo "runs/$r missing"; exit 1; }; done

echo "== 1/4 cache (two passes per scene)"
if [ ! -f cache_v4ma/.full ]; then $PY prep_cache.py && $PY prep_apparent.py && touch cache_v4ma/.full; fi

echo "== 2/4 train the two-direction model (both phaseless stacks in, pass-1 image out)"
$PY train_ddpm.py --run ddpm_envsj2_v4ma --cond ENVSj2 --steps 50000 --eval-every 5000

echo "== 3/4 simulation: one direction vs late fusion vs two-direction model, equal false alarms"
$PY ma_eval.py --two ddpm_envsj2_v4ma --one ddpm_envsj_v3 --k 32 2>&1 | tee ma_eval.txt

echo "== 4/4 real Nov 16 pairs, blind"
if ls real_scans_nov16/*_raw.npz >/dev/null 2>&1; then
  $PY real_ma.py --scans real_scans_nov16 2>&1 | tee real_ma.txt
else
  echo "no real_scans_nov16/*_raw.npz: skipping the real-scan step" | tee real_ma.txt
fi

zip -qr ma_results.zip ma_eval.txt real_ma.txt results/ma_eval_v4ma_val.* results/real_ma \
  runs/ddpm_envsj2_v4ma/*.csv runs/ddpm_envsj2_v4ma/config.json runs/ddpm_envsj2_v4ma/samples_0050000.png
echo "done -> $(pwd)/ma_results.zip  (send this back)"
