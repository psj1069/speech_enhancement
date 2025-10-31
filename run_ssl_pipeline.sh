#!/usr/bin/env bash
set -euo pipefail

# Step 1 + Step 2 automation helper for the two-stage SSL-enhanced SGMSE training.
# Usage:
#   ./run_ssl_pipeline.sh [BASE_DIR] [DENOISED_DIR] [STEP1_CKPT] [DEVICE] -- <additional train.py args>
#
# Defaults:
#   BASE_DIR     = /data1/home/psj/ai_challenge/dataset
#   DENOISED_DIR = /data1/home/psj/ai_challenge/dataset_denoised
#   STEP1_CKPT   = sgmse/ckpt/m6.ckpt   (relative to this script)
#   DEVICE       = cuda
#
# Pass extra train.py flags after a standalone `--`, for example:
#   ./run_ssl_pipeline.sh ... -- --batch_size 4 --max_epochs 100

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

default_base="/data1/home/psj/ai_challenge/dataset"
default_denoised="/data1/home/psj/ai_challenge/dataset_denoised"
default_ckpt="${SCRIPT_DIR}/ckpt/m6.ckpt"
SDE_TYPE="${SDE:-ouve}"

if [[ $# -gt 0 && "$1" != "--" ]]; then
  BASE_DIR="$1"; shift
else
  BASE_DIR="$default_base"
fi

if [[ $# -gt 0 && "$1" != "--" ]]; then
  DENOISED_DIR="$1"; shift
else
  DENOISED_DIR="$default_denoised"
fi

if [[ $# -gt 0 && "$1" != "--" ]]; then
  STEP1_CKPT="$1"; shift
else
  STEP1_CKPT="$default_ckpt"
fi

if [[ $# -gt 0 && "$1" != "--" ]]; then
  DEVICE="$1"; shift
else
  DEVICE="cuda"
fi

if [[ $# -gt 0 && "$1" == "--" ]]; then
  shift
fi
TRAIN_ARGS=("$@")

echo "### Step 1: Enhancing noisy waveforms with checkpoint: ${STEP1_CKPT}"
echo "Base dataset    : ${BASE_DIR}"
echo "Denoised output : ${DENOISED_DIR}"
echo "Device          : ${DEVICE}"
echo "Step 2 SDE      : ${SDE_TYPE}"

if [[ "${SKIP_STEP1:-0}" != "1" ]]; then
  subsets=(train valid test)
  for subset in "${subsets[@]}"; do
    src_dir="${BASE_DIR}/${subset}/noisy"
    if [[ -d "${src_dir}" ]]; then
      dest_dir="${DENOISED_DIR}/${subset}/noisy"
      echo "  - Processing subset '${subset}'"
      python enhancement.py \
        --test_dir "${src_dir}" \
        --enhanced_dir "${dest_dir}" \
        --ckpt "${STEP1_CKPT}" \
        --device "${DEVICE}"
    else
      echo "  - Skipping subset '${subset}' (directory not found: ${src_dir})"
    fi
  done
else
  echo "SKIP_STEP1=1 → skipping denoising phase."
fi

echo "### Step 2: Launching SSL-conditioned training"
train_cmd=(
  python train.py
  --backbone ncsnpp_v2
  --sde "${SDE_TYPE}"
  --base_dir "${BASE_DIR}"
  --ssl_model_bundle HUBERT_BASE
  --ssl_wave_source denoised
  --ssl_wave_base_dir "${DENOISED_DIR}"
)

if [[ "${DEVICE}" == "cuda" ]]; then
  train_cmd+=(--accelerator gpu --devices auto)
fi

train_cmd+=("${TRAIN_ARGS[@]}")

printf 'Running: %q ' "${train_cmd[@]}"
echo
"${train_cmd[@]}"
