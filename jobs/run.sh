#!/usr/bin/env bash
# Run from the repository root inside the course GPU environment.
set -euo pipefail
case "${1:-}" in
  source|reference|coral) exec python -m "scripts.train_$1" ;;
  evaluate) exec python -m src.evaluate ;;
  *) echo "Usage: bash jobs/run.sh {source|reference|coral|evaluate}" >&2; exit 2 ;;
esac
