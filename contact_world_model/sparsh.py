"""Meta Sparsh DINO ViT-S/16 adapter for paired, background-subtracted tactile frames.

Sparsh is CC-BY-NC-4.0.  The official repository is pinned under external/sparsh; weights are
resolved through the Hugging Face cache so an 88 MB binary is not duplicated in this project.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from paths import EXTERNAL_DIR, PROJECT_DIR

PROJECT_ROOT = PROJECT_DIR
SPARSH_REPOSITORY = EXTERNAL_DIR / "sparsh"
SPARSH_REVISION = "fee6a05a97330eca014b59c71ac41596fe3974a7"
HF_REPOSITORY = "facebook/sparsh-dino-small"
HF_FILENAME = "dino_vitsmall.safetensors"
INPUT_RESOLUTION = 224
PAIR_STRIDE = 5


def _vit_small():
    if not (SPARSH_REPOSITORY / "tactile_ssl" / "model" / "vision_transformer.py").is_file():
        raise FileNotFoundError(
            f"Official Sparsh source is missing at {SPARSH_REPOSITORY}. "
            "Run the setup cell in OpenVLA39_WorldModel.ipynb."
        )
    if str(SPARSH_REPOSITORY) not in sys.path:
        sys.path.insert(0, str(SPARSH_REPOSITORY))
    from tactile_ssl.model.vision_transformer import vit_small

    return vit_small


class SparshEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = _vit_small()(
            patch_size=16,
            in_chans=6,
            img_size=INPUT_RESOLUTION,
            num_register_tokens=1,
            pos_embed_fn="sinusoidal",
        )
        self.embed_dim = self.vit.embed_dim

    def load_pretrained(self) -> None:
        checkpoint = hf_hub_download(repo_id=HF_REPOSITORY, filename=HF_FILENAME)
        missing, unexpected = self.vit.load_state_dict(load_file(checkpoint), strict=False)
        if missing or unexpected:
            raise RuntimeError(
                "Sparsh source/checkpoint mismatch: "
                f"missing={missing}, unexpected={unexpected}, expected source={SPARSH_REVISION}"
            )

    def forward(self, paired_images: torch.Tensor) -> torch.Tensor:
        tokens = self.vit.forward_features(paired_images)["x_norm_patchtokens"]
        return tokens.mean(dim=1)


class SparshTactileBackbone(nn.Module):
    def __init__(self, out_dim: int = 128, pair_stride: int = PAIR_STRIDE):
        super().__init__()
        self.encoder = SparshEncoder()
        self.encoder.load_pretrained()
        self.flow_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.projection = nn.Linear(self.encoder.embed_dim + 64, out_dim)
        self.out_dim = out_dim
        self.pair_stride = pair_stride

    def forward_window(
        self,
        images: torch.Tensor,
        background: torch.Tensor | None,
        marker_flow: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, time, channels, height, width = images.shape
        if background is None:
            background = images[:, 0]
        if background.ndim != 4:
            raise ValueError(f"Expected background shape (B,C,H,W), got {background.shape}")

        flat = images.reshape(batch * time, channels, height, width)
        flat = F.interpolate(
            flat,
            size=(INPUT_RESOLUTION, INPUT_RESOLUTION),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        images = flat.reshape(batch, time, channels, INPUT_RESOLUTION, INPUT_RESOLUTION)
        background = F.interpolate(
            background,
            size=(INPUT_RESOLUTION, INPUT_RESOLUTION),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).unsqueeze(1)

        # Match the official Sparsh loader's compute_diff: (image-bg)/255 + 0.5, clipped.
        images = (images - background + 0.5).clamp_(0.0, 1.0)
        previous_index = (torch.arange(time, device=images.device) - self.pair_stride).clamp_min(0)
        previous = images[:, previous_index]
        paired = torch.cat([images, previous], dim=2)
        sparsh_features = self.encoder(
            paired.reshape(batch * time, 6, INPUT_RESOLUTION, INPUT_RESOLUTION)
        )
        if marker_flow is None:
            marker_flow = torch.zeros(
                batch, time, 3, height, width, device=images.device, dtype=images.dtype
            )
        flow_features = self.flow_encoder(
            marker_flow.reshape(batch * time, 3, height, width)
        )
        features = torch.cat([sparsh_features, flow_features], dim=-1)
        return self.projection(features).reshape(batch, time, self.out_dim)


def load_sparsh_backbone(out_dim: int = 128) -> SparshTactileBackbone:
    return SparshTactileBackbone(out_dim=out_dim)
