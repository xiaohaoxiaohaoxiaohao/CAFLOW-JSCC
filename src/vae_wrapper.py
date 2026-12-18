"""
VAE Wrapper for LDSC v3 — Latent Space Flow Matching.

Loads a pretrained Stable Diffusion VAE (frozen) and provides:
  - encode(x): image [B, 3, 256, 256] → latent [B, 4, 32, 32]
  - decode(z): latent [B, 4, 32, 32] → image [B, 3, 256, 256]

The VAE is frozen (no gradients propagated). For VAE-based training,
the encoder produces the LATENT that is sent through JSCC and corrupted
by flow matching, then the decoder reconstructs the final image.

Latent space properties:
  - SD VAE downsamples 8× (256→32 spatial, 3→4 channels)
  - Latent distribution ≈ N(0, I) (perfect for flow matching)
  - Each latent pixel has ~42×42 image receptive field
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image


# ================================================================
#  VAE model loading
# ================================================================

def _load_vae_model(device="cuda", model_id="stabilityai/sd-vae-ft-mse"):
    """Load pretrained SD VAE from HuggingFace.

    Args:
        device: target device
        model_id: HuggingFace model ID. Options:
            - "stabilityai/sd-vae-ft-mse"  (recommended, best reconstruction)
            - "CompVis/stable-diffusion-v1-4"  (original, also works)

    Returns:
        vae: loaded VAE model (nn.Module), encoder + decoder
    """
    # Project-local HF cache: the SD-VAE weights are cached under $LDSC_DATA/hf_cache
    # (same convention as scripts/eval_sgdjscc.py). Without HF_HOME the loader
    # searches the empty default cache and fails with
    # "stabilityai/sd-vae-ft-mse does not appear to have a file named config.json".
    # setdefault: never overrides an HF_HOME already set in the environment.
    os.environ.setdefault("HF_HOME", os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache')))
    try:
        from diffusers import AutoencoderKL
        # local_files_only=True: model is cached locally; avoids network timeouts
        # in offline training environments (huggingface.co unreachable).
        vae = AutoencoderKL.from_pretrained(
            model_id, torch_dtype=torch.float32, local_files_only=True)
    except (ImportError, OSError):
        # Fallback: try online (may work with network) or transformers AutoModel
        try:
            from diffusers import AutoencoderKL
            vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=torch.float32)
        except ImportError:
            print("  [VAE] diffusers not installed, trying alternative import...")
            from transformers import AutoModel
            vae = AutoModel.from_pretrained(model_id)
        print("  [VAE] diffusers not installed, trying alternative import...")
        try:
            from transformers import AutoModel
            vae = AutoModel.from_pretrained(model_id)
        except (ImportError, Exception) as e:
            raise ImportError(
                f"Cannot load VAE: {e}\n"
                "Install with: pip install diffusers transformers"
            )

    vae = vae.to(device)
    vae.eval()
    # Freeze all VAE parameters
    for p in vae.parameters():
        p.requires_grad = False
    return vae


# ================================================================
#  VAEWrapper
# ================================================================

class VAEWrapper(nn.Module):
    """Frozen pretrained VAE wrapper.

    Usage:
        vae = VAEWrapper(device="cuda")
        z = vae.encode(x)          # [B, 4, 32, 32]
        x_recon = vae.decode(z)    # [B, 3, 256, 256]

    Note:
        - VAE is frozen; does NOT require gradients
        - encode() returns the deterministic encoder output (no sampling)
        - decode() returns images in [-1, 1] range
        - latent_dim = 4096 (4×32×32)
        - latent_channels = 4
        - latent_spatial = 32
    """

    def __init__(self, device="cuda", model_id="stabilityai/sd-vae-ft-mse",
                 decoder_ckpt=None):
        super().__init__()
        print(f"Loading VAE: {model_id} ...")
        self.vae = _load_vae_model(device, model_id)
        self.device = device

        # Optional: swap in a decoder adapted to corrupted latents.
        # The stock decoder only ever saw clean latents, so at the operating
        # distortion of this system it loses ~12 dB (see
        # scripts/probe_vae_decoder_robustness.py). Fine-tuning the decoder on
        # corrupted latents recovers most of that; the checkpoint written by
        # scripts/finetune_vae_decoder_robust.py is loaded here. The ENCODER is
        # deliberately left untouched -- keeping it frozen is what makes this
        # different from jointly retraining the whole VAE.
        self.decoder_ckpt = decoder_ckpt
        if decoder_ckpt:
            _ck = torch.load(decoder_ckpt, map_location=device, weights_only=False)
            self.vae.decoder.load_state_dict(_ck["decoder"])
            if "post_quant_conv" in _ck:
                self.vae.post_quant_conv.load_state_dict(_ck["post_quant_conv"])
            print("  [decoder] adapted decoder loaded from %s"
                  % os.path.basename(decoder_ckpt))
        else:
            print("  [decoder] stock (clean-trained) decoder")

        # Latent space properties
        self.latent_channels = 4
        self.latent_spatial = 32      # for 256×256 input
        self.latent_dim = 4096        # 4 × 32 × 32
        self.downsample_factor = 8    # 256 / 32

        # Output scaling factors (SD VAE)
        self.scale_factor = 0.18215  # standard SD scaling

        # Count params (for reference)
        total = sum(p.numel() for p in self.vae.parameters())
        print(f"  VAE parameters: {total:,} (frozen)")

    @torch.no_grad()
    def encode(self, x):
        """Encode image to latent.

        Args:
            x: [B, 3, H, W] input image in [-1, 1]

        Returns:
            z: [B, 4, h, w] latent (h=H/8, w=W/8)
        """
        if x.shape[0] == 0:
            return torch.zeros(0, 4, self.latent_spatial, self.latent_spatial, device=self.device)

        # Encode via the VAE encoder
        # diffusers.AutoencoderKL.encode returns its own posterior wrapper
        encoded = self.vae.encode(x)

        # Access the diagonal Gaussian posterior and get mean
        # .latent_dist is a DiagonalGaussianDistribution
        z = encoded.latent_dist.mean

        # Scale the latent (SD standard scaling)
        z = z * self.scale_factor

        return z

    def encode_with_grad(self, x):
        """Same as encode() but keeps the autograd graph to the encoder weights.

        encode() is wrapped in @torch.no_grad() because every run before
        2026-10-22 treated the VAE as frozen. Unfreezing the encoder (the
        "let it know the downstream budget is 128 symbols" experiment) needs
        the gradient to reach it, so this variant does not detach. Mirrors
        decode_with_grad().
        """
        if x.shape[0] == 0:
            return torch.zeros(0, 4, self.latent_spatial, self.latent_spatial,
                               device=self.device)
        encoded = self.vae.encode(x)
        return encoded.latent_dist.mean * self.scale_factor

    @torch.no_grad()
    def decode(self, z):
        """Decode latent to image.

        Args:
            z: [B, 4, h, w] latent

        Returns:
            x_recon: [B, 3, H, W] reconstructed image in [-1, 1]
        """
        if z.shape[0] == 0:
            return torch.zeros(0, 3, z.shape[2]*8, z.shape[3]*8, device=self.device)

        # Un-scale
        z = z / self.scale_factor

        # Decode
        x_recon = self.vae.decode(z).sample

        # Clamp to [-1, 1] for flow matching compatibility
        return torch.clamp(x_recon, -1.0, 1.0)

    def decode_with_grad(self, z):
        """Decode latent to image, propagating gradients to z.

        Identical to decode() but NOT wrapped in torch.no_grad(): the frozen
        VAE decoder parameters have requires_grad=False so they are never
        updated, yet autograd still flows through them back to the input z.
        This lets pixel-domain losses (e.g. MSE against x) steer the JSCC
        encoder/decoder toward pixel fidelity instead of only latent MSE.
        """
        with torch.enable_grad():
            if z.shape[0] == 0:
                return torch.zeros(0, 3, z.shape[2]*8, z.shape[3]*8, device=self.device)
            z_u = z / self.scale_factor
            x_recon = self.vae.decode(z_u).sample
            return torch.clamp(x_recon, -1.0, 1.0)

    def encode_random(self, x):
        """Encode with sampling (stochastic).

        Used during training: samples z ~ q(z|x) instead of using mean.
        This gives the decoder some robustness to latent perturbations.

        Args:
            x: [B, 3, H, W] input image

        Returns:
            z: [B, 4, h, w] sampled latent
        """
        posterior = self.vae.encode(x)
        z = posterior.latent_dist.sample()
        z = z * self.scale_factor
        return z

    def forward(self, x):
        """Full autoencode pipeline (for verification/testing)."""
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon

    @torch.no_grad()
    def verify_reconstruction(self, x, num_samples=4):
        """Visualize reconstruction quality.

        Args:
            x: [B, 3, H, W] original images
            num_samples: number of samples to visualize

        Returns:
            dict with 'original' and 'reconstructed' tensors
        """
        x_recon = self.forward(x[:num_samples])
        psnr = 20 * torch.log10(2.0 / torch.sqrt(F.mse_loss(x_recon, x[:num_samples])))

        return {
            "original": x[:num_samples],
            "reconstructed": x_recon,
            "mse": F.mse_loss(x_recon, x[:num_samples]).item(),
            "psnr": psnr.item(),
        }

    @torch.no_grad()
    def latent_std(self, dataloader, num_batches=10):
        """Estimate latent distribution statistics.

        Used to verify that latent space is ≈ N(0, I) for flow matching.

        Args:
            dataloader: data iterator returning (x, _)
            num_batches: number of batches to sample

        Returns:
            dict with 'mean', 'std', 'channel_mean', 'channel_std'
        """
        all_means = []
        all_stds = []
        for i, (x, _) in enumerate(dataloader):
            if i >= num_batches:
                break
            z = self.encode(x.to(self.device))
            all_means.append(z.mean(dim=(0, 2, 3)))
            all_stds.append(z.std(dim=(0, 2, 3)))

        return {
            "mean": torch.stack(all_means).mean().item(),
            "std": torch.stack(all_stds).mean().item(),
            "channel_means": torch.stack(all_means).mean(dim=0).tolist(),
            "channel_stds": torch.stack(all_stds).mean(dim=0).tolist(),
        }


# ================================================================
#  Quick test
# ================================================================

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing VAEWrapper on {device}...")

    vae = VAEWrapper(device=device)

    # Test encode/decode
    x = torch.randn(2, 3, 256, 256, device=device)
    z = vae.encode(x)
    print(f"Encode: {x.shape} → {z.shape}")
    assert z.shape == (2, 4, 32, 32), f"Unexpected latent shape: {z.shape}"

    x_recon = vae.decode(z)
    print(f"Decode: {z.shape} → {x_recon.shape}")
    assert x_recon.shape == (2, 3, 256, 256), f"Unexpected recon shape: {x_recon.shape}"

    # Check range
    print(f"  z range=[{z.min():.3f}, {z.max():.3f}]  mean={z.mean():.4f}  std={z.std():.4f}")
    print(f"  recon range=[{x_recon.min():.3f}, {x_recon.max():.3f}]")

    # Verify reconstruction quality
    info = vae.verify_reconstruction(x)
    print(f"  Reconstruction: MSE={info['mse']:.6f}  PSNR={info['psnr']:.2f} dB")

    # Test forward (autoencode)
    x_out = vae(x)
    print(f"  Autoencode OK: range=[{x_out.min():.3f}, {x_out.max():.3f}]")

    print("\n[PASS] VAEWrapper ready for latent-space flow matching!")
