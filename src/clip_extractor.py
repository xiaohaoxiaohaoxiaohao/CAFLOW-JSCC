import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
"""
CLIP Semantic Token Extractor & Verifier for LDSC — v3 (standalone).

Uses HuggingFace transformers CLIPModel (locally cached) directly.
For multi-encoder support, see semantic_encoders.py.

Usage:
    clip = CLIPViTB32Extractor(freeze_clip=True, device="cuda")
    s = clip(x)  # [B, 512]
    v = clip.encode_for_verification(x)  # L2-normalized
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================
#  CLIP ViT-B/32 Extractor
# ================================================================

class CLIPViTB32Extractor(nn.Module):
    """CLIP ViT-B/32 semantic token extractor.

    Uses HuggingFace CLIPModel (cached locally at ~/.cache/huggingface).

    Input:  images in [-1, 1], any size (resized to 224x224)
    Output: semantic tokens s in R^{512}
    """

    def __init__(self, freeze_clip: bool = True, device: str = "cuda",
                 mock: bool = False):
        super().__init__()
        self.device = device
        self.input_size = 224
        self._mock = mock

        if mock:
            self._model = _MockEncoder(512).to(device)
            self.project = nn.Identity()
        else:
            from transformers import CLIPModel
            self._model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32", local_files_only=True
            ).to(device).eval()
            if freeze_clip:
                for p in self._model.parameters():
                    p.requires_grad = False
            # Learnable projection head
            self.project = nn.Sequential(
                nn.Linear(512, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Linear(512, 512),
            ).to(device)

        self.num_groups = 8
        self.group_dim = 64
        self.token_dim = 512
        self.hidden_dim = 512

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.min() < 0:
            x = (x + 1.0) / 2.0
        x = torch.clamp(x, 0.0, 1.0)
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._mock:
            return self._model(x)
        x = self._preprocess(x).to(self.device)
        with torch.no_grad():
            s = self._model.get_image_features(pixel_values=x)
        if hasattr(s, 'pooler_output'):  # newer HF transformers returns model output object
            s = s.pooler_output
        return self.project(s)

    @torch.no_grad()
    def encode_for_verification(self, x: torch.Tensor) -> torch.Tensor:
        if self._mock:
            s = self._model(x)
        else:
            x = self._preprocess(x).to(self.device)
            s = self._model.get_image_features(pixel_values=x)
            if hasattr(s, 'pooler_output'):  # newer HF transformers returns model output object
                s = s.pooler_output
        return F.normalize(s, p=2, dim=-1)


class _MockEncoder(nn.Module):
    """Lightweight CNN for pipeline testing."""

    def __init__(self, output_dim: int = 512):
        super().__init__()
        self.output_dim = output_dim
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(256, output_dim)

    def forward(self, x):
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        h = self.backbone(x).flatten(1)
        return self.head(h)

    def encode_for_verification(self, x):
        return F.normalize(self.forward(x), dim=-1)


# ================================================================
#  Verifier
# ================================================================

class CLIPViTB32Verifier(nn.Module):
    """CLIP verification via cosine similarity."""

    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model

    @torch.no_grad()
    def verify(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        emb_orig = self.clip_model.encode_for_verification(x)
        emb_recon = self.clip_model.encode_for_verification(x_hat)
        return (emb_orig * emb_recon).sum(dim=-1)

    def should_retransmit(self, x: torch.Tensor, x_hat: torch.Tensor,
                          threshold: float = 0.85) -> torch.Tensor:
        return self.verify(x, x_hat) < threshold


# Legacy alias
MockViTEncoder = _MockEncoder
