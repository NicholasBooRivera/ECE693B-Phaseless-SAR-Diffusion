#!/usr/bin/env bash
# One-shot consistency re-weighting test on the A100 (about 10 min total).
#   cd rw_work && bash run_rw_a100.sh
# Sends back: rw_results.zip (scorecard JSONs, scores, table). Samples (.npy) stay on the GPU box.
set -euo pipefail
cd "$(dirname "$0")"
export P452_DATA=v3

python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print(torch.cuda.get_device_name(0))"
pip install -q numpy scipy h5py matplotlib 2>/dev/null || true

SPEC="ddpm_envsj_v3@eta=1,k=32"
echo "== 1/3 sampling 500 scenes x 32 (DDIM 50, eta=1) + scoring s1 / mean4..mean32"
python eval_recon.py --methods "ddpm:${SPEC}" 2>&1 | tee log_ddpm.txt
echo "== 2/3 consistency re-weighting of the same samples"
python eval_recon.py --methods "rw:${SPEC}" 2>&1 | tee log_rw.txt
echo "== 3/3 table"
python results_table.py 2>&1 | tee rw_table.txt || python eval_recon.py --table 2>&1 | tee rw_table.txt

zip -qr rw_results.zip runs/eval/v3_val/*.json runs/eval/v3_val/rw_*_scores.npy log_ddpm.txt log_rw.txt rw_table.txt
echo "done -> $(pwd)/rw_results.zip  (send this back)"
