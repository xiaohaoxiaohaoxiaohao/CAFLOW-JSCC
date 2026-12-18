"""
Semantic Encoder Abstraction Layer for LDSC.

Encoders:
  - CLIP ViT-B/32 (512-dim, locally cached)
  - SigLIP ViT-B/16 (768-dim, hf-mirror.com)
  - DINOv2 ViT-B/14 (768-dim, hf-mirror.com)
  - DualStream (SigLIP + DINOv2, 1024-dim compressed)

Interface:
  - encode(x) → [B, token_dim]           semantic tokens for JSCC
  - encode_for_verification(x) → [B, dim] L2-normalized for HARQ
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================
#  Base class
# ================================================================

class SemanticEncoder(nn.Module):
    """Unified encoder interface."""

    def __init__(self):
        super().__init__()
        self.project = nn.Identity()  # learnable adapter, overridden by subclasses

    def forward(self, x):
        """nn.Module forward delegating to encode() for compatibility."""
        return self.encode(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode_for_verification(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def token_dim(self) -> int:
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError

    @property
    def verification_dim(self) -> int:
        return self.token_dim

    @property
    def hidden_dim(self) -> int:
        return self.token_dim


# ================================================================
#  ImageNet normalization for SigLIP / DINOv2
# ================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def _normalize_imagenet(x):
    """x in [0,1] → ImageNet normalized."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# ================================================================
#  CLIP ViT-B/32 Encoder
# ================================================================

class CLIPViTB32Encoder(SemanticEncoder):
    """CLIP ViT-B/32 — 512-dim, via HuggingFace transformers (locally cached)."""

    def __init__(self, freeze: bool = True, device: str = "cuda",
                 pretrained: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        from transformers import CLIPModel

        self.model = CLIPModel.from_pretrained(pretrained, local_files_only=True).to(device)
        if freeze:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad = False
        self._tok_dim = self.model.config.projection_dim  # 512
        self._dev = device

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.min() < 0:
            x = (x + 1) / 2
        x = torch.clamp(x, 0.0, 1.0)
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        mean = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self._preprocess(x.to(self._dev))
        with torch.no_grad():
            out = self.model.get_image_features(pixel_values=x)
        return out  # [B, 512], CLIP-normalized

    def encode_for_verification(self, x: torch.Tensor) -> torch.Tensor:
        s = self.encode(x)
        return F.normalize(s, p=2, dim=-1)

    @property
    def token_dim(self) -> int: return self._tok_dim

    @property
    def name(self) -> str: return "CLIP-ViT-B/32"

    @property
    def verification_dim(self) -> int: return self._tok_dim

    @property
    def hidden_dim(self) -> int: return self._tok_dim


# ================================================================
#  SigLIP Encoder
# ================================================================

class SigLIPEncoder(SemanticEncoder):
    """SigLIP ViT — sigmoid-loss vision encoder, stronger than CLIP."""

    def __init__(self, model_id: str = "google/siglip-base-patch16-256",
                 freeze: bool = True, device: str = "cuda"):
        super().__init__()
        from transformers import SiglipVisionModel

        self.model = SiglipVisionModel.from_pretrained(model_id, dtype=torch.float32)
        self.model.to(device).eval()
        self._tok_dim = self.model.config.hidden_size
        self._img_size = self.model.config.image_size
        self._dev = device

        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

        # Learnable project head (fine-tunes raw encoder → JSCC input)
        self.project = nn.Sequential(
            nn.Linear(self._tok_dim, self._tok_dim),
            nn.LayerNorm(self._tok_dim),
        ).to(device)

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.min() < 0:
            x = (x + 1) / 2
        x = torch.clamp(x, 0.0, 1.0)
        if x.shape[-1] != self._img_size:
            x = F.interpolate(x, size=(self._img_size, self._img_size),
                              mode="bilinear", align_corners=False)
        return _normalize_imagenet(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self._preprocess(x).to(self._dev)
        with torch.no_grad():
            out = self.model(x)
        raw = out.pooler_output if hasattr(out, 'pooler_output') and out.pooler_output is not None \
            else out.last_hidden_state[:, 0, :]
        return self.project(raw)

    def encode_for_verification(self, x: torch.Tensor) -> torch.Tensor:
        s = self.encode(x)
        return F.normalize(s, p=2, dim=-1)

    @property
    def token_dim(self) -> int: return self._tok_dim

    @property
    def name(self) -> str: return "SigLIP-B/16"

    @property
    def hidden_dim(self) -> int: return self._tok_dim


# ================================================================
#  DINOv2 Encoder
# ================================================================

class DINOv2Encoder(SemanticEncoder):
    """DINOv2 ViT — self-supervised visual features, strong spatial encoding."""

    def __init__(self, model_id: str = "facebook/dinov2-base",
                 freeze: bool = True, device: str = "cuda"):
        super().__init__()
        from transformers import Dinov2Model

        self.model = Dinov2Model.from_pretrained(model_id, dtype=torch.float32)
        self.model.to(device).eval()
        self._tok_dim = self.model.config.hidden_size
        self._img_size = self.model.config.image_size
        self._dev = device

        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

        # Learnable project head
        self.project = nn.Sequential(
            nn.Linear(self._tok_dim, self._tok_dim),
            nn.LayerNorm(self._tok_dim),
        ).to(device)

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.min() < 0:
            x = (x + 1) / 2
        x = torch.clamp(x, 0.0, 1.0)
        if x.shape[-1] != self._img_size:
            x = F.interpolate(x, size=(self._img_size, self._img_size),
                              mode="bilinear", align_corners=False)
        return _normalize_imagenet(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self._preprocess(x).to(self._dev)
        with torch.no_grad():
            out = self.model(x)
        return out.last_hidden_state[:, 0, :]

    def encode_for_verification(self, x: torch.Tensor) -> torch.Tensor:
        s = self.encode(x)
        return F.normalize(s, p=2, dim=-1)

    @property
    def token_dim(self) -> int: return self._tok_dim

    @property
    def name(self) -> str: return "DINOv2-B/14"

    @property
    def hidden_dim(self) -> int: return self._tok_dim


# ================================================================
#  Dual-Stream Encoder (SigLIP global + DINOv2 spatial)
# ================================================================

class DualStreamEncoder(SemanticEncoder):
    """SigLIP global semantics + DINOv2 spatial features, compressed to 1024-dim."""

    def __init__(self, compressed_dim: int = 1024,
                 freeze: bool = True, device: str = "cuda"):
        super().__init__()
        self.siglip = SigLIPEncoder(freeze=freeze, device=device)
        self.dinov2 = DINOv2Encoder(freeze=freeze, device=device)
        self._tok_dim = compressed_dim
        self._dev = device

        raw_dim = self.siglip.token_dim + self.dinov2.token_dim  # 768 + 768 = 1536
        self.compress = nn.Sequential(
            nn.Linear(raw_dim, compressed_dim),
            nn.LayerNorm(compressed_dim),
            nn.GELU(),
            nn.Linear(compressed_dim, compressed_dim),
        ).to(device)
        self.project = self.compress  # alias for training pipeline compatibility

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        s_sig = self.siglip.encode(x)
        s_dino = self.dinov2.encode(x)
        return self.compress(torch.cat([s_sig, s_dino], dim=-1))

    def encode_for_verification(self, x: torch.Tensor) -> torch.Tensor:
        s_sig = self.siglip.encode(x)
        return F.normalize(s_sig, p=2, dim=-1)

    @property
    def token_dim(self) -> int: return self._tok_dim

    @property
    def name(self) -> str: return "SigLIP+DINOv2 (dual-stream)"

    @property
    def hidden_dim(self) -> int:
        return self.siglip.token_dim + self.dinov2.token_dim


# ================================================================
#  Factory
# ================================================================

def create_encoder(encoder_type: str, device: str = "cuda",
                   freeze: bool = True, **kwargs) -> SemanticEncoder:
    encoder_type = encoder_type.lower().replace("-", "").replace("_", "")
    if encoder_type in ("clip", "clipextractor", "clipvitb32"):
        return CLIPViTB32Encoder(freeze=freeze, device=device)
    elif encoder_type == "siglip":
        return SigLIPEncoder(freeze=freeze, device=device, **kwargs)
    elif encoder_type in ("dinov2", "dino"):
        return DINOv2Encoder(freeze=freeze, device=device, **kwargs)
    elif encoder_type in ("dual", "dualstream"):
        return DualStreamEncoder(freeze=freeze, device=device, **kwargs)
    else:
        raise ValueError(f"Unknown encoder: {encoder_type}. Options: clip, siglip, dinov2, dual")


# ================================================================
#  Test
# ================================================================

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing semantic encoders on {device}...\n")

    x = torch.randn(2, 3, 256, 256, device=device)

    for enc_type, cls in [("CLIP", CLIPViTB32Encoder),
                           ("SigLIP", SigLIPEncoder),
                           ("DINOv2", DINOv2Encoder),
                           ("DualStream", DualStreamEncoder)]:
        print(f"[{enc_type}]")
        try:
            enc = cls(freeze=True, device=device)
            s = enc.encode(x)
            v = enc.encode_for_verification(x)
            n_train = sum(p.numel() for p in enc.parameters() if p.requires_grad)
            n_frozen = sum(p.numel() for p in enc.parameters() if not p.requires_grad)
            print(f"  Name: {enc.name}")
            print(f"  Token: {list(s.shape)}, norm={s.norm(dim=-1).mean():.2f}")
            print(f"  Verify: {list(v.shape)}, |v|={v.norm(dim=-1).mean():.3f}")
            print(f"  Params: {n_frozen/1e6:.1f}M frozen + {n_train/1e6:.1f}M trainable")
            print("  OK\n")
        except Exception as e:
            print(f"  SKIP: {e}\n")

    print("[DONE] All encoders tested")
