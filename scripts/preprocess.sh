#!/usr/bin/env bash
# Preprocess BHive basic blocks.
#
# Defaults to Ray backend for parallel processing.
# For very large datasets or cloud processing, consider Modal (removed from
# this repo but straightforward to re-add — see preprocess_modal.py in git history).
#
# Usage:
#   ./scripts/preprocess.sh                                  # Ray, all CPUs
#   ./scripts/preprocess.sh --max-blocks 500                 # Ray, 500 blocks
#   ./scripts/preprocess.sh --ray-cpus 4                     # Ray, 4 CPUs
#   ./scripts/preprocess.sh --backend local --max-blocks 500 # local, sequential (debugging)
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m src.pipeline.preprocess --config configs/default.yaml --backend ray "$@"
