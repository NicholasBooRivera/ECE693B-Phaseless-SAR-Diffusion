#!/usr/bin/env bash
# Blind run of the phaseless envelope-stack diffusion model over the Nov 8 real scans (a few minutes on the A100).
# Put the scans' *_raw.npz files in ~/rw_work/real_scans/ first.
#   cd ~/rw_work && bash run_real_a100.sh
set -euo pipefail
cd "$(dirname "$0")"
export P452_DATA=v3
python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"
n=$(ls real_scans/*_raw.npz 2>/dev/null | wc -l); [ "$n" -gt 0 ] || { echo "no *_raw.npz files in real_scans/"; exit 1; }
echo "== $n scans; envelope stack only; range calibration +2 ft fix (cal 3.535 m); height 6.0 ft"
python3 real_batch.py --scans real_scans/*_raw.npz --run ddpm_envsj_v3 --cal 3.535 --h-ft 6.0 --out results/real_batch
python3 real_batch_fig.py results/real_batch
zip -qr real_results.zip results/real_batch/summary.json results/real_batch/real_batch.png
echo "done -> $(pwd)/real_results.zip  (send this back)"
