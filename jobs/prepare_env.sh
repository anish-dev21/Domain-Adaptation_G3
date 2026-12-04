#!/bin/bash

# Adapted from the Trustworthy AI course material (Guides/IAI-cluster/PrepareVenv.sh): default root changed to ~/p4.

#SBATCH --job-name=PrepareVenv
#SBATCH --partition=iai
#SBATCH --account=student
#SBATCH --time=00:25:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=shard:turing:1
#SBATCH --output=PrepareVenv_%j.out

set -euo pipefail
umask 077
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?GPU allocation required}"
LANE="${1:-126}"
case "$LANE" in
  126|130) ;;
  *) echo "Use: sbatch PrepareVenv.sh [126|130]"; exit 2 ;;
esac
PYTHON_VERSION=3.14.8
TORCH_VERSION=2.14.1
VISION_VERSION=0.29.1
STUDENT_ROOT="${STUDENT_ROOT:-$HOME/p4}"
# Each environment has its own folder named after its versions: a new version
# is built beside the old ones, and runs started on an old one can finish there.
ENV_ID="py3.14.8-torch2.14.1-cu$LANE"
ENVDIR="$STUDENT_ROOT/envs/$ENV_ID"
IMAGE="$ENVDIR/python.sif"
VENV="$ENVDIR/venv"
mkdir -p "$ENVDIR"

# The venv lives in the bound home directory; no writable overlay is needed.
if ! mkdir "$STUDENT_ROOT/envs/.prepare-lock" 2>/dev/null; then
  echo "Another setup is running. Wait for it; see step 6 of Your first cluster job in Using the IAI cluster.html, if a setup job was cancelled."
  exit 1
fi
trap 'rmdir "$STUDENT_ROOT/envs/.prepare-lock"' EXIT
START=$SECONDS
if [ ! -f "$IMAGE" ]; then
  apptainer pull "$IMAGE" "docker://python:$PYTHON_VERSION-slim-trixie"
fi

if [ ! -f "$ENVDIR/ready.json" ]; then
  apptainer exec --cleanenv --nv --bind "$STUDENT_ROOT:$STUDENT_ROOT" "$IMAGE" \
    bash -s -- "$VENV" "$LANE" "$TORCH_VERSION" "$VISION_VERSION" <<'SETUP'
set -euo pipefail
python3 -m venv "$1"
# Python 3.14 venvs add an alias whose name starts with a mathematical pi
# (U+1D70B). On this cluster's NFS home, such names do not appear in directory
# listings, so `rm -r` could never delete the environment. Remove the alias.
"$1/bin/python" -c 'import os, sys; p = os.path.join(sys.argv[1], "bin", chr(0x1D70B) + "thon"); os.path.lexists(p) and os.remove(p)' "$1"
"$1/bin/python" -m pip install --no-cache-dir --only-binary=:all: --timeout 120 --retries 3 \
  "torch==$3+cu$2" "torchvision==$4+cu$2" \
  --index-url "https://download.pytorch.org/whl/cu$2" --extra-index-url https://pypi.org/simple
SETUP
fi

# Recheck the installed environment even when setup has already completed.
# The marker is replaced atomically on success and removed only on failure, so
# training jobs starting during a recheck still see a ready environment.
if ! apptainer exec --cleanenv --nv --bind "$STUDENT_ROOT:$STUDENT_ROOT" "$IMAGE" \
  "$VENV/bin/python" - "$LANE" "$PYTHON_VERSION" "$TORCH_VERSION" "$VISION_VERSION" "$ENVDIR/ready.json" <<'CHECK'
import json
import platform
import sys
from pathlib import Path

import torch
import torchvision

lane, python_version, torch_version, vision_version, destination = sys.argv[1:]
assert platform.python_version() == python_version
assert torch.__version__.split("+")[0] == torch_version
assert torchvision.__version__.split("+")[0] == vision_version
assert torch.version.cuda == {"126": "12.6", "130": "13.0"}[lane]
assert torch.cuda.is_available(), "No CUDA GPU visible; environment is not ready."
x = torch.ones((32, 32), device="cuda", dtype=torch.float32, requires_grad=True)
loss = (x @ x).mean()
loss.backward()
torch.cuda.synchronize()
assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
facts = {"python": platform.python_version(), "torch": torch.__version__,
         "torchvision": torchvision.__version__, "cuda_runtime": torch.version.cuda,
         "gpu": torch.cuda.get_device_name(), "gpu_check": "PASS"}
path = Path(destination)
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
temporary.replace(path)
print(json.dumps(facts, indent=2))
CHECK
then
  rm -f "$ENVDIR/ready.json"
  echo "Environment check failed; see the error above. Only $ENVDIR was used;"
  echo "other environments were not changed."
  exit 1
fi
echo "Environment ready in $ENVDIR. Setup/check elapsed: $((SECONDS - START)) seconds."
echo "Next: sbatch StudentBatch.sh $LANE"
