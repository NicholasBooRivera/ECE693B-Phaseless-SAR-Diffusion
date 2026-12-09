#!/usr/bin/env bash
# cloud_setup.sh -- run ONCE on the Jetstream2 instance, after upload_to_cloud.ps1 copied ~/p452.
#
#   bash ~/p452/cloud_setup.sh /media/volume/<your-volume-name>     # with a volume (recommended)
#   bash ~/p452/cloud_setup.sh                                      # no volume: runs/ stays on the root disk
#
# Installs a venv with CUDA PyTorch matched to the instance's driver, puts runs/ on the volume (so
# checkpoints survive deleting the instance), and runs check_cache.py.
set -euo pipefail
cd "$HOME/p452"
VOL="${1:-}"

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
CUDA=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+')
MAJ=${CUDA%%.*}; MIN=${CUDA#*.}
if (( MAJ > 12 || (MAJ == 12 && MIN >= 8) )); then IDX=cu128
elif (( MAJ == 12 && MIN >= 6 )); then IDX=cu126
else echo "driver supports only CUDA $CUDA; need >= 12.6. Ask Jetstream support or use a newer image."; exit 1
fi
echo "driver CUDA $CUDA -> torch wheel $IDX"

echo "== packages"
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv tmux > /dev/null
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q torch --index-url "https://download.pytorch.org/whl/$IDX"
.venv/bin/pip install -q numpy scipy h5py matplotlib

if [ -n "$VOL" ]; then
  echo "== runs/ -> $VOL/runs"
  sudo mkdir -p "$VOL/runs" && sudo chown -R "$USER" "$VOL/runs"
  if [ -d runs ] && [ ! -L runs ]; then cp -rn runs/. "$VOL/runs/" && rm -rf runs; fi
  ln -sfn "$VOL/runs" runs
fi

echo "== checks"
.venv/bin/python check_cache.py
echo
echo "Setup done. Start training inside tmux so it survives disconnects, e.g.:"
echo "  tmux new -s bpj  '.venv/bin/python train_ddpm.py --run ddpm_bpj_v3  --cond BPj  2>&1 | tee -a runs_ddpm_bpj_v3.log'"
echo "  tmux new -s envj '.venv/bin/python train_ddpm.py --run ddpm_envj_v3 --cond ENVj 2>&1 | tee -a runs_ddpm_envj_v3.log'"
echo "Detach with Ctrl-b d; reattach with: tmux attach -t bpj"
