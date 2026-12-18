# Released weights

The checkpoints are hosted outside git (they total ~850 MB):

    <WEIGHTS_URL>            e.g. a GitHub Release asset or a Hugging Face repo

Unpack `ldsc_weights.tar` into the repository root. The resulting layout is
what every script expects:

```
checkpoints_j03_anchor_det/model_vae_050000.pt   33.6 M SwinJSCC + 67.5 M CA-LFM DiT
checkpoints_vae_joint_ft_det/joint_ft_det.pt     CRA-aligned DiT + VAE decoder (447 MB)
checkpoints_vae_decoder_ft/decoder_ft.pt         Stage-2 decoder, ablation only (189 MB)
checkpoints_jscc_stats/power_norm_stats.pt       frozen TX statistics, CelebA 1/3072
checkpoints_jscc_stats/power_norm_stats_afhq*.pt same for AFHQ 128/256/512/1024
models_zoo/face-parsing/                         SegFormer face parser (mIoU)
models_zoo/face_detection_yunet_2023mar.onnx     YuNet (mAP)
```

If you need to repack a raw training checkpoint yourself:

```bash
python weights/repack_weights.py \
    --ckpt checkpoints_j03_anchor_det/model_vae_050000.pt \
    --out  model_vae_050000_slim.pt
```

## What is deliberately not released

* Intermediate checkpoints of the four CRA stages, the five ODE-step variants,
  the ten SNR-mismatch variants, and the four AFHQ rates. They are one-line
  evaluator flags away from the delivered model (see README) and would add
  tens of gigabytes.
* Baseline weights (DeepJSCC, SwinJSCC, DiffJSCC, CDDM). They are regenerated
  with the official repositories; `docs/BASELINES.md` gives the exact commands
  and `results/rd_manifest.json` records the files used for the paper.
* The SD-VAE backbone. It is fetched from `stabilityai/sd-vae-ft-mse` at first
  use; only the CRA-adapted decoder is shipped (inside `joint_ft_det.pt`).

## Licence

`joint_ft_det.pt` and `decoder_ft.pt` contain a decoder derived from
SD-VAE-ft-mse and are distributed under **CreativeML Open RAIL-M**. The two
other files are original weights. See `../THIRD_PARTY.md`.
