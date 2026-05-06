#!/usr/bin/env bash
# Train the pointer network instruction scheduler.
#
# Defaults to Ray backend for parallel llvm-mca scoring.
# For larger-scale or GPU runs, consider Modal (removed from this repo but
# straightforward to re-add — see train_modal.py in git history).
#
# Usage:
#   ./scripts/train.sh                                        # Ray, all CPUs
#   ./scripts/train.sh --max-steps 100                        # quick test
#   ./scripts/train.sh --ray-cpus 12                          # Ray, 12 CPUs
#   ./scripts/train.sh --backend local --max-steps 100        # local, sequential (debugging)
set -euo pipefail
cd "$(dirname "$0")/.."

BACKEND="ray"
ARGS=()

# Parse --backend flag, pass everything else through
while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend)
            BACKEND="$2"
            shift 2
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

case "$BACKEND" in
    local)
        uv run python -m src.train --config configs/default.yaml "${ARGS[@]}"
        ;;
    ray)
        uv run python -m src.train_ray --config configs/default.yaml "${ARGS[@]}"
        ;;
    *)
        echo "Unknown backend: $BACKEND (use ray or local)"
        exit 1
        ;;
esac
