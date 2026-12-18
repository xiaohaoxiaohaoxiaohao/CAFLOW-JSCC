# How the baselines were produced

All baselines were trained on the same leak-free splits as our system
(`splits/`) and evaluated with the same 200-image / 500-image passes and the
same evaluator (`src/eval_vae.py`, metric conventions in the root README).
`results/rd_manifest.json` and `results/rd_manifest_afhq.json` record the exact
checkpoint file behind each point.

## Rate convention

`K` real channel uses for a `256 x 256` image, `rho = K / 393216`.

| K (real symbols) | rho | DeepJSCC `C_channel` | SwinJSCC `C` | CDDM `C` |
|---|---|---|---|---|
| 128 | 1/3072 | 2 | 2 | 2 |
| 256 | 1/1536 | 4 | 4 | 4 |
| 512 | 1/768 | 8 | 8 | 8 |
| 1024 | 1/384 | 16 | 16 | 16 |

## DeepJSCC (MSE and MSE+LPIPS)

Front end from the DiffJSCC repository, `n_downsample=5`, 30,001 steps, AdamW,
LR 5e-4, AWGN, SNR range 0-14 dB during training.

```bash
cd baselines/DiffJSCC-main
# CelebA-HQ
python train.py --config configs/train_jscc_celeba256_k256.yaml --name celeba_k256
# AFHQ (learning rate and step budget unchanged; the configs set devices/dirs)
python train.py --config configs/train_jscc_afhq256_k256.yaml --name afhq256_k256
```

The perception-tuned variant fine-tunes the same front end with an LPIPS term:

```bash
python scripts/train_perceptual_jscc.py --C 4 --init logs/afhq256_k256/version_*/checkpoints/step=30000.ckpt
```

(`--C` is `C_channel`; the AFHQ 128-symbol twin reuses `checkpoints_deepjscc_perc_afhq`.)

## DiffJSCC (post-processor)

The released ControlLDM, applied unchanged at 50 denoising steps, conditioned on
the front-end reconstruction, a BLIP caption, and the link SNR
(`inference_cldm.py`). It was trained at `rho = 1/768`; using it at `1/3072` is
outside its authors' operating regime, which the paper states explicitly.

## SwinJSCC (SA&RA and w/o)

Released `main.py`, `tiny5`, trained from scratch on DIV2K, tested on the
CelebA-HQ or AFHQ split.

```bash
cd baselines/SwinJSCC-main
# CelebA-HQ 128 symbols (5 stages, C=2)
python main.py --training --trainset DIV2K --testset celeba_split \
    --model 'SwinJSCC_w/_SAandRA' --model_size tiny5 --C 2 \
    --multiple-snr=-5,0,5,10 --epochs 80 --lr 2e-5
# AFHQ: --testset afhq_split --multiple-snr=10
# w/o SA&RA: --model 'SwinJSCC_w/o_SAandRA'
```

Checks on the runs used for the paper:

* CelebA-HQ `C=2` (both SA&RA and w/o) finished at **epoch 80**.
* The higher-rate CelebA-HQ runs used the same recipe; the `C=16` checkpoint
  behind the rate sweep is the epoch-60 file.
* AFHQ used `--multiple-snr=10` rather than the four-SNR schedule, and
  `--epochs 80`. Learning rate 1e-4 diverges on AFHQ after ~20 epochs; every
  AFHQ run uses 2e-5.
* SwinJSCC's checkpoints do not record the rate, so each history directory
  carries a `.C` file written by our chain script.

Evaluation does not call `main.py`; `src/swin_jscc.py` rebuilds the network and
loads the `.model` file (strict load, no missing/unexpected keys).

## CDDM

Retrained from the official code at all four rates, same splits and image set.
The driver is `scripts/train_cddm_128sym.py`; the adaptations are in
`../patches/README.md`. Headline settings: `C=2` (128 real symbols),
`UNET_CH=32` (fixed so the network width does not grow with rate), 200 epochs of
channel-diffusion training, 3 epochs of decoder re-fitting through the sampler,
93 reverse steps at 10 dB. The 10 dB run is the row of Table II; the six other
SNRs of Fig. 4 are a zero-shot sweep of the same weights
(`--stage eval --snr ...`), with the receiver conditioned on the true SNR.

## Reference numbers in the CSVs

`results/celeba_full.csv` (CelebA-HQ, 200 images, seven SNRs) and
`results/rd6_afhq.csv` (AFHQ, 500 images, four rates) are the exact files behind
Table II, Fig. 4, and Fig. 5. `results/cddm_row*.csv` are the corresponding CDDM
rows. Any number in the paper can be traced to one of these files.
