# Third-party components

This repository contains original code (Apache-2.0) plus thin adapters around
third-party models. The third-party code is **not** copied here; it is fetched
from the official repositories. The table records what each component is and
under which terms it is used.

| Component | Used for | Source | Licence |
|---|---|---|---|
| SD-VAE-ft-mse | latent encoder/decoder (frozen encoder; decoder adapted by CRA) | `stabilityai/sd-vae-ft-mse` (Hugging Face) | CreativeML Open RAIL-M |
| SwinJSCC | inherited JSCC codec; weights retrained here | https://github.com/semcomm/SwinJSCC | see repository |
| DiffJSCC | released latent-diffusion post-processor; DeepJSCC front end | https://github.com/mingyuyng/DiffJSCC | see repository |
| CDDM | channel-denoising diffusion baseline, retrained here | https://github.com/wutong21/CDDM | see repository |
| SegFormer face parsing | mIoU task metric | `jonathandinu/face-parsing` (Hugging Face) | see model card |
| YuNet | mAP face-detection metric | OpenCV Zoo | Apache-2.0 |
| CLIP ViT-B/32 | CLIP cosine metric | `openai/clip-vit-base-patch32` | MIT |
| DINOv2 ViT-S/14 | DINOv2 cosine metric | `facebook/dinov2-small` | Apache-2.0 |
| LPIPS (AlexNet) | perceptual metric | `lpips` package | BSD-2-Clause |
| DISTS | perceptual metric | `DISTS-pytorch` | see repository |
| DreamSim | human-judgement similarity metric | `dreamsim` | MIT |
| CelebA-HQ, AFHQ | evaluation corpora (not redistributed) | see paper | research / CC BY-NC |

## Weights

* `model_vae_050000.pt` holds the SwinJSCC codec and the CA-LFM DiT trained from
  scratch; no third-party weights are embedded.
* `joint_ft_det.pt` holds the CRA-aligned DiT **and a VAE decoder that is a
  derivative of SD-VAE-ft-mse**. Because the RAIL-M terms attach to derivatives,
  this file is distributed under CreativeML Open RAIL-M, not Apache-2.0. The
  RAIL-M use restrictions (no unlawful, harmful, or medically/legally
  determinative uses; no discrimination) apply to this file.
