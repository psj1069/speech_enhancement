#!/usr/bin/env python3
"""
dataset integrity 검사 스크립트.
예상대로 16 kHz wav 파일인지, NaN/Inf/무음 구간이 있는지 확인합니다.

Usage:
    python scripts/check_dataset.py --base_dir /path/to/dataset --subset train valid test
"""

import argparse
import glob
import os
from typing import Iterable, List

import numpy as np
import soundfile as sf


def scan_subset(base_dir: str, subset: str, threshold: float = 1e-4) -> None:
    for kind in ("clean", "noisy"):
        pattern = os.path.join(base_dir, subset, kind, "*.wav")
        files: List[str] = glob.glob(pattern)
        if not files:
            print(f"[WARN] {subset}/{kind} 폴더에서 wav 파일을 찾지 못했습니다.")
            continue

        bad_nan, bad_silence, sr_mismatch = [], [], []
        for wav_path in files:
            try:
                data, sr = sf.read(wav_path)
            except Exception as exc:
                print(f"[ERROR] {wav_path}: 파일을 읽지 못했습니다 ({exc})")
                continue

            if sr != 16000:
                sr_mismatch.append((wav_path, sr))

            if np.isnan(data).any() or np.isinf(data).any():
                bad_nan.append(wav_path)

            peak = np.max(np.abs(data))
            if peak < threshold:
                bad_silence.append((wav_path, peak))

        print(f"[{subset}/{kind}] 총 {len(files)}개 검사 완료")
        if bad_nan:
            print(f"  - NaN/Inf 포함 파일: {len(bad_nan)}개")
            for path in bad_nan[:5]:
                print("    *", path)
        if bad_silence:
            print(f"  - 거의 무음 파일(peak<{threshold}): {len(bad_silence)}개")
            for path, peak in bad_silence[:5]:
                print(f"    * {path} (peak={peak:.3e})")
        if sr_mismatch:
            print(f"  - 샘플레이트 mismatch: {len(sr_mismatch)}개")
            for path, sr in sr_mismatch[:5]:
                print(f"    * {path} (sr={sr})")
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGMSE 데이터셋 점검 스크립트")
    parser.add_argument("--base_dir", required=True, help="데이터셋 루트 (train/valid/test 하위)")
    parser.add_argument(
        "--subset",
        nargs="+",
        default=["train", "valid", "test"],
        help="검사할 subset 목록 (default: train valid test)",
    )
    parser.add_argument(
        "--silence_threshold",
        type=float,
        default=1e-4,
        help="무음으로 간주할 peak 절댓값 임계값 (default: 1e-4)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    for subset in args.subset:
        scan_subset(args.base_dir, subset, threshold=args.silence_threshold)


if __name__ == "__main__":
    main()

