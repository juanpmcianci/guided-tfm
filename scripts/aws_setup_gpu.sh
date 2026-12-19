#!/usr/bin/env bash
# Bootstrap an AWS Deep Learning OSS Nvidia Driver AMI (Ubuntu 22.04/24.04) EC2 instance
# (recommended: g5.4xlarge [A10G 24GB + 64GB RAM] or g6.4xlarge [L4 24GB + 64GB RAM])
# and launch Impulse-T1-TrackA across all 142 BeyondArena datasets inside tmux.
set -euo pipefail

REPO_URL="${REPO_URL:?Set REPO_URL (e.g. https://x-access-token:<GH_TOKEN>@github.com/juanpmcianci/guided-tfm.git)}"
WORKDIR="${WORKDIR:-$HOME/guided-tfm}"
MODE="${MODE:-fold0_142}"

sudo apt-get update -y && sudo apt-get install -y git tmux python3-venv python3-pip

if [ ! -d "$WORKDIR" ]; then
  git clone --depth 1 "$REPO_URL" "$WORKDIR"
else
  git -C "$WORKDIR" pull --ff-only
fi

cd "$WORKDIR"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install structured-data-models tabarena data-foundry autogluon.tabular lightgbm catboost pytabkit sentence-transformers scikit-learn
pip install --no-deps -e .

tmux new-session -d -s impulse "cd $WORKDIR && source .venv/bin/activate && PYTHONPATH=. python experiments/impulse/run_beyondarena_cuda.py --mode $MODE 2>&1 | tee run_cuda.log"
echo "Launched Impulse-T1-TrackA in tmux session 'impulse'. Attach with: tmux attach -t impulse"
