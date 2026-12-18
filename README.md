# CAFlow-JSCC: Ultra-Low-Rate Generative Semantic
Communication via One-Step Compression-Aware
Latent Flow Matching

Reference code for the manuscript submitted to *CAFlow-JSCC: Ultra-Low-Rate Generative Semantic
Communication via One-Step Compression-Aware
Latent Flow Matching* (under review). The system transmits a
`256 x 256` image as 128 real channel symbols (`rho = 1/3072`) through a frozen
SD-VAE encoder and a SwinJSCC codec, and reconstructs it with

* **CA-LFM**: a one-step DiT velocity refiner anchored at the compression-aware
  effective SNR `t(gamma_eff)`, trained with stop-gradient (gradient decoupling);
* **CRA**: coupled receiver adaptation that aligns the refiner and the inherited
  VAE decoder so the decoder is no longer fitted only to clean latents.

The released model is the delivered `1/3072` operating point; the scripts also
reproduce the CelebA-HQ comparison, the AFHQ rate sweep, and every ablation.

## Overview

![CAFlow-JSCC System Architecture](figures/arch/fig1_system_arch.png)
*Fig. 1. Overview of the CAFlow-JSCC framework: (a) end-to-end ultra-low-rate semantic link at $\rho = 1/3072$ (128 real channel symbols); (b) 14-block AdaLN-Zero DiT refiner.*

### Three-stage training protocol & latent transport geometry

![Three-Stage Training Protocol](figures/arch/fig2_training_stages.png)
*Fig. 2. Three-stage training protocol: (a) Stage 1 one-step CA-LFM with stop-gradient decoupling, (b) Stage 2 surrogate decoder adaptation, and (c) Stage 3 joint CRA semantic alignment.*

![Latent-Space Transport Geometry](figures/arch/fig3_flow_geometry.png)
*Fig. 3. Conceptual latent-space transport geometry comparing channel-only anchoring, Stage 1 CA-LFM one-step MMSE, and Stage 3 joint CRA manifold alignment at $\rho = 1/3072$, SNR = 10 dB.*

## Key Results

### CelebA-HQ ($\rho = 1/3072$, AWGN)

![CelebA-HQ Metrics vs SNR](figures/celeba/celeba_snr6.png)
*Per-image metrics versus SNR under AWGN at $\rho = 1/3072$ on 200 held-out CelebA-HQ images.*

![CelebA-HQ Qualitative Comparison](figures/celeba/qual_paper_cddm.png)
*Qualitative comparison on CelebA-HQ at SNR = 10 dB under AWGN (annotated with per-image PSNR / LPIPS).*

### AFHQ ($\rho = 1/3072$, AWGN)

![AFHQ Qualitative Comparison](figures/qual_afhq.png)
*Qualitative comparison on AFHQ at SNR = 10 dB under AWGN (annotated with per-image PSNR and magnified eye insets).*

## Repository layout

```
src/            model, training and evaluation library
  train_ldsc_vae.py          Stage 1 (refiner + codec), Stage 2/3 drivers are in scripts/
  flow_matching.py           conditional flow matching and the one-step Euler map
  diffusion_dit.py           DiT backbone
  swin_jscc.py               SwinJSCC codec (snr_rx support)
  power_norm_fix.py          frozen per-symbol normalisation (batch-independent TX)
  eval_vae.py                the evaluator used by every table
scripts/        experiment entry points (see "Reproducing the paper")
configs/        YAML configurations actually used
splits/         exact train/test file lists and split rules (no images)
results/        per-image CSVs behind the paper's tables and figures
figures/        architecture diagrams (arch/) and CelebA-HQ / AFHQ result figures
weights/        where the released checkpoints go (not in git)
patches/        adaptations applied to the official baseline repositories
docs/           baseline commands, evaluation protocol
```

## Environment

Python 3.10+ with CUDA 12.1. The versions used for the paper are pinned in
`requirements.txt`; any `torch` 2.x with `torchmetrics.image` works.

```bash
conda create -n ldsc python=3.10 -y && conda activate ldsc
pip install -r requirements.txt
```

The SD-VAE weights (`stabilityai/sd-vae-ft-mse`) are fetched from the Hugging
Face Hub on first use. Set `HF_HOME` if you want them cached elsewhere.

## Data

The datasets are **not** redistributed (CelebA-HQ and AFHQ licence terms
forbid it). Arrange the images in the layout the scripts expect and point
`LDSC_DATA` at the root:

```
$LDSC_DATA/splits/celeba_hq_256/{train,test}/data/*.png     # 27k / 3k
$LDSC_DATA/splits/afhq_256/{train,test}/data/*.png          # 14.6k / 1.5k
```

`splits/celeba_hq_256_{train,test}.txt` and `splits/afhq_256_{train,test}.txt`
list the exact file names of the de-duplicated split used in the paper; copy
those files from your own download into the folders above. `splits/README.md`
records the split rule. The first 200 test images carry the CelebA-HQ
comparison; the first 500 AFHQ test images carry the rate sweep.

```bash
export LDSC_ROOT=$(pwd)
export LDSC_DATA=/path/to/data
```

## Weights

Download `ldsc_weights.tar` from `<WEIGHTS_URL>` and unpack it into the
repository root. Expected layout:

```
checkpoints_j03_anchor_det/model_vae_050000.pt   codec + CA-LFM refiner (1/3072)
checkpoints_vae_joint_ft_det/joint_ft_det.pt     CRA-aligned refiner + VAE decoder
checkpoints_vae_decoder_ft/decoder_ft.pt         Stage-2 decoder (ablation only)
checkpoints_jscc_stats/power_norm_stats*.pt      frozen transmitter statistics
models_zoo/face-parsing/                         SegFormer face parser for mIoU
```

`weights/repack_weights.py` strips the optimizer and EMA copies from a raw
training checkpoint (1.6 GB -> ~400 MB) if you are packaging your own run.

Two third-party models are fetched separately:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('jonathandinu/face-parsing', local_dir='models_zoo/face-parsing')
PY
curl -L -o models_zoo/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

Baselines are **not** included. Clone their official repositories into
`baselines/` and apply the small adaptations in `patches/`:

| System | Upstream |
|---|---|
| DeepJSCC / DiffJSCC | https://github.com/mingyuyng/DiffJSCC |
| SwinJSCC | https://github.com/semcomm/SwinJSCC |
| CDDM | https://github.com/wutong21/CDDM |

## Reproducing the paper

Every command assumes `LDSC_ROOT` and `LDSC_DATA` are set and the weights and
baseline checkpoints are in place. `results/rd_manifest.json` records the exact
checkpoint file of each baseline used for the numbers in the paper.

**Table II and Fig. 4 — CelebA-HQ, 200 images, seven SNRs**

```bash
python scripts/eval_celeba_full.py --num 200 \
    --snrs=-5,-2.5,0,2.5,5,7.5,10 --out results/celeba_full.csv
python scripts/make_celeba_snr_6panel.py          # -> results/figures/celeba/celeba_snr6.png
```

CDDM is scored by its own pipeline (it needs the channel-denoising sampler):

```bash
python scripts/train_cddm_128sym.py --stage eval --snr 10 --num 200 \
    --out-dir baselines/cddm/run_1_3072 --eval-out /tmp/cddm_recon
python scripts/eval_cddm_six.py --recon-dir /tmp/cddm_recon --out /tmp/cddm_row.csv
python scripts/eval_cddm_dreamsim.py --recon-dir /tmp/cddm_recon --out /tmp/cddm_dream.csv
```

**Fig. 5 — AFHQ rate sweep, 500 images, four rates**

```bash
python scripts/gen_cbr_recon.py --corpus afhq --num 500 \
    --rates 128,256,512,1024 --systems ours,deepjscc,deepjscc_perc,diffjscc,swin
python scripts/eval_cbr_extra_metrics.py --corpus afhq     # LPIPS/DISTS/DreamSim/CLIP/DINOv2
python scripts/eval_rd6_metrics.py --corpus afhq           # PSNR/SSIM/MS-SSIM + merge
python scripts/make_rd_afhq_6panel.py
```

**Table V — CRA alignment stages**

```bash
# Stage 1: frozen decoder, no joint alignment
python scripts/eval_celeba_full.py --systems ours --ours-joint none --num 200 --snrs=10
# Stage 2: decoder adapted alone
python scripts/eval_celeba_full.py --systems ours --ours-joint none \
    --ours-decoder checkpoints_vae_decoder_ft/decoder_ft.pt --num 200 --snrs=10
# Stage 3 (ours): default
python scripts/eval_celeba_full.py --systems ours --num 200 --snrs=10
```

**Tables VI and VII — sampling steps and SNR-estimation mismatch**

```bash
for n in 1 2 5 10 20; do
  python scripts/eval_celeba_full.py --systems ours --num 200 --snrs=10 \
      --ode-steps $n --ode-method euler --tag ours_n$n
done
for d in -5 -3 0 3 5; do
  for g in 0 10; do
    python scripts/eval_celeba_full.py --systems ours --num 200 --snrs=$g \
        --snr-delta $d --tag snr${g}_d$d
  done
done
```

**Latency** (Table IV, Table VI): `python scripts/measure_component_latency.py`
and `python scripts/measure_ode_latency.py`.

## Protocol

* One image per transmission, batch size 1, no channel coding.
* The transmitter's per-symbol mean/variance is frozen on the training split
  (`power_norm_stats*.pt`); nothing in the receiver path depends on the batch.
* One Euler step unless stated; the evaluator default is Heun, so pass
  `--ode-method euler` when reproducing step-count tables.
* Metrics are computed in the decoder-output domain, per image, by the single
  evaluator in `src/eval_vae.py`: PSNR/SSIM/MS-SSIM on `[-1,1]`, LPIPS (AlexNet)
  on `[-1,1]`, DISTS on `[0,1]`, CLIP ViT-B/32 and DINOv2 cosine, SegFormer
  face-parsing mIoU, YuNet mAP, rFID with
  `FrechetInceptionDistance(feature=2048, normalize=True)` on float `[0,1]`.
* rFID reference sets differ across the 200-, 500-, and 1000-image passes; do
  not compare absolute rFID across tables.

## Licence

Code: Apache-2.0 (`LICENSE`). Released weights contain a fine-tuned SD-VAE
decoder and are therefore distributed under the CreativeML Open RAIL-M licence
of `stabilityai/sd-vae-ft-mse`; see `THIRD_PARTY.md`. Datasets are not
redistributed.

## Citation

```bibtex
@article{ldsc_tccn,
  title   = {...},
  author  = {...},
  journal = {},
  year    = {2026},
  note    = {under review}
}
```
