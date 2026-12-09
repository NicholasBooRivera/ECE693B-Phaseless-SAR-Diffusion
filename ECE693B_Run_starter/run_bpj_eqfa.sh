#!/usr/bin/env bash
# Control experiment: Run's coherent-only diffusion models, scored at equal false alarms next to the
# envelope-stack and combined models (about 20 min on the A100).
# Needs runs/ddpm_bpj_v3/{ckpt.pt,config.json} and runs/ddpm_bpj_vcfg_v3/{ckpt.pt,config.json} in rw_work.
#
#   cd ~/rw_work
#   nohup bash run_bpj_eqfa.sh > bpj.log 2>&1 &
#   tail -f bpj.log
set -euo pipefail
cd "$(dirname "$0")"
export P452_DATA=v3
PY=python3
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print('GPU:', torch.cuda.get_device_name(0))"
for r in ddpm_bpj_v3 ddpm_bpj_vcfg_v3; do
  [ -f runs/$r/ckpt.pt ] && [ -f runs/$r/config.json ] || { echo "missing runs/$r/ckpt.pt or config.json"; exit 1; }
done

ENVS="ddpm_envsj_v3@eta=1,k=32"; COMB="ddpm_envsjbpj_v3@eta=1,k=32"
BPJ="ddpm_bpj_v3@eta=1,k=32";    VCFG="ddpm_bpj_vcfg_v3@eta=1,k=32"

echo "== 1/2 sample 500 x 32 for the two coherent-only models"
$PY eval_recon.py --methods "ddpm:$BPJ" "ddpm:$VCFG" 2>&1 | tee log_eval_bpj.txt

echo "== 2/2 score all four at equal false alarms"
$PY scr_breakdown.py --ddpm "$ENVS" "$COMB" "$BPJ" "$VCFG" --equal-fa 2>&1 | tee scr_bpj.txt
$PY xr_check.py --ddpm "$ENVS" "$COMB" "$BPJ" "$VCFG" --equal-fa 2>&1 | tee xr_bpj.txt
$PY offset_check.py --ddpm "$ENVS" "$COMB" "$BPJ" "$VCFG" 2>&1 | tee offset_bpj.txt

zip -qr bpj_results.zip scr_bpj.txt xr_bpj.txt offset_bpj.txt log_eval_bpj.txt \
  results/scr_breakdown_v3_val_eqfa.* results/xr_check_v3_val_eqfa.* \
  runs/eval/v3_val/ddpm_ddpm_bpj_v3* runs/eval/v3_val/ddpm_ddpm_bpj_vcfg_v3* -x "*.npy"
echo "done -> $(pwd)/bpj_results.zip  (send this back)"
