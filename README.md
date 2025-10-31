# SSL-Conditioned SGMSE

This repository extends the original **Speech Enhancement and Dereverberation with Diffusion-based Generative Models (SGMSE)** implementation with self-supervised speech conditioning and practical utilities for dataset cleaning and visualization.

Key additions:

- **Two-step pipeline** – Step 1 denoises the mixture with the published `m6.ckpt` checkpoint; Step 2 trains a diffusion model that is conditioned on the denoised waveform.
- **Frozen speech SSL encoder** – HuBERT / wav2vec 2.0 embeddings are pooled, projected, and injected into the diffusion U-Net time embedding.
- **Automation & diagnostics** – Shell helpers for preprocessing, bad-file removal, sanity checks, and spectrogram inspection.

---

## Repository layout

```
sgmse/
├── calc_metrics.py             # Clean/noisy/enhanced metric evaluation
├── enhancement.py              # Stand-alone inference script
├── run_ssl_pipeline.sh         # Step1 denoise + Step2 SSL training
├── run_ssl_sanity.sh           # Quick smoke test for SSL conditioning
├── visualize_triplets.py       # Waveform + spectrogram comparison
├── scripts/
│   ├── check_dataset.py        # NaN / Inf / silence / SR checks
│   └── remove_bad_files.sh     # Move noisy/clean pairs listed in bad_files.txt
└── sgmse/                      # Lightning modules, data modules, backbones
```

`train.py` and `enhancement.py` remain the main entrypoints; the `sgmse/` package now supports SSL conditioning and optional denoised waveforms.

---

## Installation

```bash
conda create -n sgmse python=3.11
conda activate sgmse
pip install -r requirements.txt
```

Optional: `wandb` (enabled by default), `git-lfs` if you intend to store large checkpoints, and any torchaudio SSL bundles you plan to use (HuBERT, wav2vec 2.0, etc.).

---

## Dataset preparation

Expected directory layout:

```
sample_16k/
 ├── train/
 │    ├── clean/*.wav
 │    └── noisy/*.wav
 ├── valid/
 │    ├── clean/*.wav
 │    └── noisy/*.wav
 └── test/
      ├── clean/*.wav
      └── noisy/*.wav
```

All waveforms should be 16 kHz and normalized to ±1. Use the helper to examine potential issues:

```bash
python scripts/check_dataset.py --base_dir /path/to/sample_16k
```

If NaN/Inf or near-silent files appear, remove or fix them. Maintain the list in `scripts/bad_files.txt` and move offending noisy/clean pairs with:

```bash
bash scripts/remove_bad_files.sh
```

---

## Step 1 – Pre-denoise with the published SGMSE checkpoint

Use the original `m6.ckpt` (VoiceBank-DEMAND) to create denoised waveforms that will feed the SSL encoder:

```bash
python enhancement.py \
  --test_dir sample_16k/train/noisy \
  --enhanced_dir sample_16k/train_denoised/noisy \
  --ckpt ckpt/m6.ckpt \
  --device cuda
```

Repeat for `valid` and `test`. `run_ssl_pipeline.sh` automates this step and the subsequent training; set `SKIP_STEP1=1` if the denoised data already exists.

---

## Step 2 – SSL-conditioned training

Major modifications in this fork:

- `SpecsDataModule` can return `(X, Y, noisy_wave, ssl_wave)` when `return_waveform=True`.
- `ScoreModel` loads a frozen torchaudio SSL bundle (via `--ssl_model_bundle`), pools the features (`--ssl_pooling`), projects them through a small MLP, and injects them into every residual block.
- LazyLinear layers are bootstrapped to avoid DDP errors, and NaN outputs are detected so validation metrics are skipped rather than crashing.

Quick smoke test:

```bash
CUDA_VISIBLE_DEVICES=0 run_ssl_sanity.sh
```

Full automation (denoise + training):

```bash
CUDA_VISIBLE_DEVICES=0,1 \
SDE=sbve \
./run_ssl_pipeline.sh /path/to/sample_16k /path/to/sample_16k_denoised ckpt/m6.ckpt cuda -- \
  --loss_type data_prediction \
  --l1_weight 0.5 \
  --pesq_weight 0.0005 \
  --lr 5e-5 \
  --precision 16-mixed \
  --gradient_clip_val 1.0 \
  --batch_size 4 \
  --num_eval_files 0
```

Start with conservative hyper-parameters (low `--pesq_weight`, gradient clipping, mixed precision). Increase `--num_eval_files` once training stabilizes; it is common for PESQ/STOI to be skipped while the model produces NaN outputs.

---

## Inference

```bash
python enhancement.py \
  --test_dir sample_16k/test/noisy \
  --enhanced_dir enhanced_ssl \
  --ckpt logs/ssl_run/last.ckpt \
  --ssl_wave_dir sample_16k_denoised/test/noisy
```

`--ssl_wave_dir` is required if you trained with `--ssl_wave_source denoised`; otherwise the noisy waveform is used as SSL input.

---

## Evaluation

```bash
python calc_metrics.py \
  --clean_dir sample_16k/test/clean \
  --noisy_dir sample_16k/test/noisy \
  --enhanced_dir enhanced_ssl
```

Producing average PESQ / ESTOI / SI-SDR as well as per-file CSV logs. Use `visualize_triplets.py` for qualitative inspection:

```bash
python visualize_triplets.py \
  --noisy_dir sample_16k/test/noisy \
  --m6_dir sample_16k_denoised/test/noisy \
  --ssl_m6_dir enhanced_ssl_m6 \
  --ssl_dir enhanced_ssl \
  --filenames sound1001.wav sound1002.wav \
  --save_dir comparison_figs
```

---

## Training tips

- **Watch for NaNs.** Lower the learning rate, reduce `--pesq_weight`, or clip gradients if `train_loss_step` becomes NaN. Dataset cleaning scripts help eliminate corrupted files.
- **STFT parameters.** Defaults (`n_fft=510`, `hop_length=128`, `num_frames=256`) keep U-Net downsampling aligned. Adjust with care – ensure frequency/time dimensions remain divisible by powers of two.
- **Large checkpoints.** GitHub blocks files >100 MB. Add `ckpt/*.ckpt` to `.gitignore` or host checkpoints elsewhere.

---

## Citation

Please cite the original SGMSE paper when using this repository:

```bibtex
@article{richter2023speech,
  title={Speech Enhancement and Dereverberation with Diffusion-Based Generative Models},
  author={Richter, Julius and Welker, Simon and Lemercier, Jean-Marie and Lay, Bunlong and Gerkmann, Timo},
  journal={IEEE/ACM Transactions on Audio, Speech, and Language Processing},
  volume={31},
  pages={2351--2364},
  year={2023}
}
```

---

## License

This project follows the MIT License of the upstream SGMSE repository. Any pretrained checkpoints bundled with the original work remain subject to their respective licenses.
