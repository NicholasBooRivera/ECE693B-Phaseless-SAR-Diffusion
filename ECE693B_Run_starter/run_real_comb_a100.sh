#!/usr/bin/env bash
# Same blind real-scan run, with the combined model (envelope stack + coherent image). A few minutes on the A100.
#   cd ~/rw_work && bash run_real_comb_a100.sh
set -euo pipefail
cd "$(dirname "$0")"
export P452_DATA=v3
python3 -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"
[ -f runs/ddpm_envsjbpj_v3/ckpt.pt ] || { echo "runs/ddpm_envsjbpj_v3/ckpt.pt missing"; exit 1; }
n=$(ls real_scans/*_raw.npz 2>/dev/null | wc -l); [ "$n" -gt 0 ] || { echo "no *_raw.npz files in real_scans/"; exit 1; }
echo "== $n scans; combined model; same calibration (cal 3.535 m, height 6.0 ft)"
python3 real_batch.py --scans real_scans/*_raw.npz --run ddpm_envsjbpj_v3 --cal 3.535 --h-ft 6.0 --out results/real_batch_comb
python3 real_batch_fig.py results/real_batch_comb
zip -qr real_comb_results.zip results/real_batch_comb/summary.json results/real_batch_comb/real_batch.png
echo "done -> $(pwd)/real_comb_results.zip  (send this back)"
