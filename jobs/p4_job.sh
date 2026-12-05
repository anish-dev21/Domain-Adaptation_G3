#!/bin/bash
#SBATCH --job-name=p4
#SBATCH --partition=iai
#SBATCH --account=student
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --gres=shard:turing:1
#SBATCH --output=p4_%j.out

# Adapted from the Trustworthy AI course material (Guides/IAI-cluster/StudentBatch.sh).
# Usage, from the repo root:  sbatch jobs/p4_job.sh MODULE [ARGS]
#   e.g.  sbatch jobs/p4_job.sh unittest tests.test_coral
#         sbatch jobs/p4_job.sh scripts.train_source

set -euo pipefail
umask 077
export APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?GPU allocation required}"
MODULE="${1:?Usage: sbatch jobs/p4_job.sh MODULE [ARGS]}"
shift

LANE="${LANE:-126}"
STUDENT_ROOT="${STUDENT_ROOT:-$HOME/p4}"
REPO="$STUDENT_ROOT/Domain-Adaptation_G3"
ENVDIR="$STUDENT_ROOT/envs/py3.14.8-torch2.14.1-cu$LANE"
IMAGE="$ENVDIR/python.sif"
VENV="$ENVDIR/venv"
if [ ! -f "$IMAGE" ] || [ ! -f "$ENVDIR/ready.json" ]; then
  echo "Environment not ready. Run: sbatch jobs/prepare_env.sh $LANE"
  exit 1
fi

# passed into the container: where MNIST is, where results go
export APPTAINERENV_MNIST_ROOT="$STUDENT_ROOT/data/mnist"
export APPTAINERENV_RUN_DIR="${RUN_DIR:-$REPO/runs}"
export APPTAINERENV_SEED="${SEED:-0}"
export APPTAINERENV_ANGLE="${ANGLE:-45}"
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export APPTAINERENV_SLURM_JOB_ID="${SLURM_JOB_ID:-}"
export APPTAINERENV_GIT_COMMIT="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"

apptainer exec --cleanenv --nv --bind "$STUDENT_ROOT:$STUDENT_ROOT" --pwd "$REPO" "$IMAGE" \
  "$VENV/bin/python" -u -m "$MODULE" "$@"