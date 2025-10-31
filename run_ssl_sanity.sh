#!/usr/bin/env bash
set -euo pipefail

# Quick smoke test for SGMSE+SSL integration.
# Usage:
#   ./run_ssl_sanity.sh [DATA_DIR] [SSL_BUNDLE] [POOLING]
#
# Defaults:
#   DATA_DIR   : /data1/home/psj/ai_challenge/dataset
#   SSL_BUNDLE : HUBERT_BASE
#   POOLING    : mean
#
# The script executes a fast_dev_run so that the frozen SSL encoder loads
# and the projection MLP parameters are initialized without a full training loop.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_DIR="${1:-/data1/home/psj/ai_challenge/dataset}"
SSL_BUNDLE="${2:-HUBERT_BASE}"
SSL_POOLING="${3:-mean}"

python train.py \
  --backbone ncsnpp_v2 \
  --sde ouve \
  --base_dir "${DATA_DIR}" \
  --batch_size 2 \
  --fast_dev_run 5 \
  --num_eval_files 0 \
  --ssl_model_bundle "${SSL_BUNDLE}" \
  --ssl_pooling "${SSL_POOLING}" \
  --nolog
