#!/usr/bin/env bash
# Guided recipe on the PHASELESS envelope-stack model (v-prediction, cosine schedule, min-SNR 5, 10% input
# dropout for classifier-free guidance), scored in simulation at equal false alarms and run blind on the real scans.
# Uses Run's trained weights in runs/ddpm_envsj_vcfg_v3/ if present; otherwise trains them (about 75 min).
#   cd ~/rw_work && nohup bash run_guided_a100.sh > guided.log 2>&1 &  ;  tail -f guided.log
set -euo pipefail
cd "$(dirname "$0")"
export P452_DATA=v3
PY=python3
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"
RUN=ddpm_envsj_vcfg_v3
if [ -f runs/$RUN/ckpt.pt ] && [ -f runs/$RUN/config.json ] && grep -q '"cond_drop": 0.1' runs/$RUN/config.json; then
  echo "== 1/4 using existing weights in runs/$RUN"
else
  echo "== 1/4 training $RUN (about 75 min)"
  $PY train_ddpm.py --run $RUN --cond ENVSj --param v --schedule cosine --min-snr 5 --cond-drop 0.1 --steps 50000 --eval-every 5000
fi

G0="$RUN@eta=1,k=32"; G1="$RUN@eta=1,w=1,k=32"
ENVS="ddpm_envsj_v3@eta=1,k=32"; COMB="ddpm_envsjbpj_v3@eta=1,k=32"
echo "== 2/4 sample 500 x 32, without guidance (w=0) and with guidance (w=1)"
$PY eval_recon.py --methods "ddpm:$G0" "ddpm:$G1" 2>&1 | tee log_eval_guided.txt
echo "== 3/4 simulation scores at equal false alarms"
$PY scr_breakdown.py --ddpm "$ENVS" "$G0" "$G1" "$COMB" --equal-fa 2>&1 | tee scr_guided.txt
$PY xr_check.py --ddpm "$ENVS" "$G0" "$G1" --equal-fa 2>&1 | tee xr_guided.txt
$PY offset_check.py --ddpm "$ENVS" "$G0" "$G1" 2>&1 | tee offset_guided.txt

echo "== 4/4 blind real-scan runs, each with its own simulation equal-FA thresholds"
for w in 0 1; do
  tag="envsj_vcfg_v3"; [ "$w" = 1 ] && tag="envsj_vcfg_v3_w=1"
  read TM TS < <($PY - "$tag" <<'PYEOF'
import csv, re, sys
tag = sys.argv[1]; t = {}
for row in csv.reader(open("results/scr_breakdown_v3_val_eqfa.csv")):
    m = re.match(r"(.+) (mean32|1 sample) \(t=([0-9.]+)\)$", row[0])
    if m and m.group(1) == tag:
        t[m.group(2)] = m.group(3)
print(t["mean32"], t["1 sample"])
PYEOF
)
  echo "-- w=$w: thresholds average $TM, single sample $TS"
  $PY real_batch.py --scans real_scans/*_raw.npz --run $RUN --w $w --t-model $TM --t-sample $TS \
      --cal 3.535 --h-ft 6.0 --out results/real_batch_guided_w$w
  $PY real_batch_fig.py results/real_batch_guided_w$w
done

zip -qr guided_results.zip scr_guided.txt xr_guided.txt offset_guided.txt log_eval_guided.txt \
  results/scr_breakdown_v3_val_eqfa.* results/xr_check_v3_val_eqfa.* \
  results/real_batch_guided_w0/summary.json results/real_batch_guided_w0/real_batch.png \
  results/real_batch_guided_w1/summary.json results/real_batch_guided_w1/real_batch.png \
  runs/eval/v3_val/ddpm_${RUN}* runs/$RUN/*.csv runs/$RUN/config.json -x "*.npy"
echo "done -> $(pwd)/guided_results.zip  (send this back)"
