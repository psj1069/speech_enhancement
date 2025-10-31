#!/usr/bin/env bash
set -euo pipefail

# 기본 설정
BASE_DIR="/data1/home/psj/ai_challenge/sample_16k"
BAD_LIST="$(dirname "$0")/bad_files.txt"
BACKUP_DIR="${BASE_DIR}/bad_wavs_$(date +%Y%m%d_%H%M%S)"

mkdir -p "${BACKUP_DIR}"

if [[ ! -f "${BAD_LIST}" ]]; then
  cat <<'EOF' > "${BAD_LIST}"
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3275.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3276.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3277.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3278.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3279.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3280.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3281.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3282.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3283.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3284.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3285.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3286.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3287.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3288.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3289.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3290.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3291.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3292.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3293.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3294.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3295.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3296.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3297.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3298.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3299.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3300.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3301.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3302.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3303.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3304.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3305.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3306.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3307.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3308.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3309.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3310.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3311.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3312.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3313.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3314.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3315.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3316.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3317.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3318.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3319.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3320.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3321.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3322.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3323.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3324.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3325.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3326.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3327.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3328.wav
/data1/home/psj/ai_challenge/sample_16k/valid/noisy/sound3329.wav
EOF
  echo "Created default bad file list at ${BAD_LIST}"
fi

echo "Moving listed files to ${BACKUP_DIR}"

while read -r noisy_path; do
  [[ -z "${noisy_path}" ]] && continue
  if [[ ! -f "${noisy_path}" ]]; then
    echo "[WARN] Skipping missing file: ${noisy_path}"
    continue
  fi

  rel="${noisy_path#${BASE_DIR}/}"
  target_dir="${BACKUP_DIR}/$(dirname "${rel}")"
  mkdir -p "${target_dir}"
  mv "${noisy_path}" "${target_dir}/"
  echo "Moved noisy: ${noisy_path}"

  clean_path="${noisy_path/noisy/clean}"
  if [[ -f "${clean_path}" ]]; then
    rel_clean="${clean_path#${BASE_DIR}/}"
    target_dir_clean="${BACKUP_DIR}/$(dirname "${rel_clean}")"
    mkdir -p "${target_dir_clean}"
    mv "${clean_path}" "${target_dir_clean}/"
    echo "Moved clean : ${clean_path}"
  else
    echo "[WARN] Matching clean file not found: ${clean_path}"
  fi
done < "${BAD_LIST}"

echo "Backup completed at ${BACKUP_DIR}"
