#!/usr/bin/env python
import argparse
import os
import sys
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


LABELS = [
    ("noisy", "Noisy Input"),
    ("m6", "Step1 (m6)"),
    ("ssl_m6", "Step2 Input"),
    ("ssl", "SSL Output"),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="세 가지 버전의 음성(Noisy / m6 / SSL)을 파형과 스펙트로그램으로 비교합니다."
    )
    parser.add_argument("--noisy_dir", required=True, help="노이즈 wav가 위치한 디렉터리")
    parser.add_argument("--m6_dir", required=True, help="m6로 정제된 wav 디렉터리")
    parser.add_argument("--ssl_dir", required=True, help="SSL 학습 결과 wav 디렉터리")
    parser.add_argument("--ssl_m6_dir", required=True, help="Step2 학습 입력(denoised for SSL) wav 디렉터리")
    parser.add_argument(
        "--filenames",
        nargs="*",
        help="비교할 파일 이름 목록. 지정하지 않으면 세 디렉터리의 교집합을 사용합니다.",
    )
    parser.add_argument(
        "--save_dir",
        default=None,
        help="저장할 디렉터리. 지정하지 않으면 plt.show()로 화면에 표시합니다.",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=None,
        help="리샘플링할 샘플레이트. 기본(None)은 원본 샘플레이트 유지.",
    )
    parser.add_argument(
        "--n_fft", type=int, default=512, help="STFT FFT 크기 (default: 512)"
    )
    parser.add_argument(
        "--hop_length", type=int, default=128, help="STFT hop length (default: 128)"
    )
    return parser.parse_args()


def intersection_filenames(*dirs):
    file_sets = []
    for directory in dirs:
        file_sets.append({p.name for p in Path(directory).glob("*.wav")})
    intersection = set.intersection(*file_sets)
    return sorted(intersection)


def load_wave(wav_path, target_sr=None):
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {wav_path}")
    y, sr = librosa.load(wav_path, sr=target_sr)
    return y, sr


def plot_pair(ax_wave, ax_spec, signal, sr, title, n_fft=512, hop_length=128):
    time_axis = np.arange(len(signal)) / sr
    ax_wave.plot(time_axis, signal, linewidth=0.8)
    ax_wave.set_title(f"{title} - Waveform")
    ax_wave.set_xlabel("Time [s]")
    ax_wave.set_ylabel("Amplitude")

    spec = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length)
    spec_db = librosa.amplitude_to_db(np.abs(spec) + 1e-10, ref=np.max)
    img = librosa.display.specshow(
        spec_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="hz",
        cmap="magma",
        ax=ax_spec,
    )
    ax_spec.set_title(f"{title} - Spectrogram")
    fig = ax_spec.get_figure()
    cbar = fig.colorbar(img, ax=ax_spec, format="%+2.0f dB")
    cbar.ax.set_ylabel("dB", rotation=270, labelpad=15)


def visualize_triplet(noisy_dir, m6_dir, ssl_m6_dir, ssl_dir, filename, args):
    paths = {
        "noisy": os.path.join(noisy_dir, filename),
        "m6": os.path.join(m6_dir, filename),
        "ssl_m6": os.path.join(ssl_m6_dir, filename),
        "ssl": os.path.join(ssl_dir, filename),
    }

    data = {}
    srs = {}
    for key, label in LABELS:
        wav_path = paths[key]
        y, sr = load_wave(wav_path, target_sr=args.sr)
        data[key] = y
        srs[key] = sr

    fig, axes = plt.subplots(len(LABELS), 2, figsize=(12, 10), sharex=False)
    fig.suptitle(filename, fontsize=16)

    for row, (key, label) in enumerate(LABELS):
        wave_ax = axes[row, 0]
        spec_ax = axes[row, 1]
        plot_pair(
            wave_ax,
            spec_ax,
            data[key],
            srs[key],
            label,
            n_fft=args.n_fft,
            hop_length=args.hop_length,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def main():
    args = parse_args()
    filenames = args.filenames
    if not filenames:
        filenames = intersection_filenames(
            args.noisy_dir, args.m6_dir, args.ssl_m6_dir, args.ssl_dir
        )
        if not filenames:
            print("세 디렉터리 모두에 공통으로 존재하는 wav 파일이 없습니다.", file=sys.stderr)
            sys.exit(1)

    save_dir = None
    if args.save_dir:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    for fname in filenames:
        fig = visualize_triplet(
            args.noisy_dir, args.m6_dir, args.ssl_m6_dir, args.ssl_dir, fname, args
        )
        if save_dir:
            out_path = save_dir / f"{Path(fname).stem}_compare.png"
            fig.savefig(out_path, dpi=200)
            plt.close(fig)
            print(f"Saved: {out_path}")
        else:
            plt.show()


if __name__ == "__main__":
    main()
