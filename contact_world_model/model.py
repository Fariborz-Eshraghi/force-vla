"""Shared two-finger tactile encoder, causal temporal core, and multi-task prediction heads."""

from __future__ import annotations

import torch
import torch.nn as nn


def quat_wxyz_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    shape = q.shape[:-1]
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*shape, 3, 3)


def rotmat_to_6d(rotation: torch.Tensor) -> torch.Tensor:
    return torch.cat([rotation[..., :, 0], rotation[..., :, 1]], dim=-1)


def sixd_to_rotmat(d6: torch.Tensor) -> torch.Tensor:
    first, second = d6[..., :3], d6[..., 3:]
    first = first / first.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    second = second - (first * second).sum(-1, keepdim=True) * first
    second = second / second.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    third = torch.cross(first, second, dim=-1)
    return torch.stack([first, second, third], dim=-1)


class SmallTactileCNN(nn.Module):
    """Fast baseline for the simulated FOTS domain."""

    def __init__(self, in_resolution: int = 96, out_dim: int = 128, in_channels: int = 6):
        super().__init__()

        def block(in_channels: int, out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
                nn.GroupNorm(8, out_channels),
                nn.GELU(),
            )

        self.net = nn.Sequential(
            block(in_channels, 32),
            block(32, 64),
            block(64, 96),
            block(96, 128),
            block(128, 128),
        )
        with torch.no_grad():
            flat_dim = self.net(torch.zeros(1, in_channels, in_resolution, in_resolution)).numel()
        self.projection = nn.Linear(flat_dim, out_dim)
        self.out_dim = out_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.projection(self.net(images).flatten(1))


class TactileEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, out_dim: int):
        super().__init__()
        self.backbone = backbone
        self.out_dim = out_dim

    def forward(
        self,
        images: torch.Tensor,
        background: torch.Tensor | None = None,
        marker_flow: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hasattr(self.backbone, "forward_window"):
            return self.backbone.forward_window(images, background, marker_flow)
        batch, time = images.shape[:2]
        if marker_flow is None:
            marker_flow = torch.zeros_like(images)
        combined = torch.cat([images, marker_flow], dim=2)
        features = self.backbone(combined.reshape(batch * time, *combined.shape[2:]))
        return features.reshape(batch, time, self.out_dim)


class CausalTCNBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.convolution = nn.Conv1d(
            dim, dim, kernel_size, padding=self.left_padding, dilation=dilation
        )
        # LayerNorm acts across channels independently at each timestep. GroupNorm on a (B,C,T)
        # tensor would also aggregate over T and silently leak future-window statistics.
        self.norm = nn.LayerNorm(dim)
        self.activation = nn.GELU()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.convolution(features)
        if self.left_padding:
            residual = residual[..., : -self.left_padding]
        residual = self.norm(residual.transpose(1, 2)).transpose(1, 2)
        return features + self.activation(residual)


class CausalTCN(nn.Module):
    def __init__(self, dim: int, n_blocks: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList(
            [CausalTCNBlock(dim, dilation=2**index) for index in range(n_blocks)]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = features.transpose(1, 2)
        for block in self.blocks:
            features = block(features)
        return features.transpose(1, 2)


class CausalGRU(nn.Module):
    def __init__(self, dim: int, n_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(dim, dim, num_layers=n_layers, batch_first=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(features)
        return output


class ContactWorldModel(nn.Module):
    """One shared representation with slip, pose, force, and grasp-onset readouts."""

    def __init__(
        self,
        backbone: nn.Module,
        backbone_out_dim: int,
        temporal_dim: int = 128,
        temporal_type: str = "tcn",
        position_mean_mm: list[float] | None = None,
        position_std_mm: list[float] | None = None,
    ):
        super().__init__()
        self.encoder = TactileEncoder(backbone, backbone_out_dim)
        self.fusion = nn.Linear(2 * backbone_out_dim + 1, temporal_dim)
        if temporal_type == "tcn":
            self.temporal = CausalTCN(temporal_dim)
        elif temporal_type == "gru":
            self.temporal = CausalGRU(temporal_dim)
        else:
            raise ValueError(f"Unknown temporal_type={temporal_type!r}")
        self.slip_classification = nn.Linear(temporal_dim, 1)
        self.slip_regression = nn.Linear(temporal_dim, 2)
        self.pose = nn.Linear(temporal_dim, 9)  # xyz millimetres + continuous 6D rotation
        self.force = nn.Linear(temporal_dim, 2)
        self.contact_onset = nn.Linear(temporal_dim, 1)
        self.object_lost = nn.Linear(temporal_dim, 1)
        # The held cube sits ~121 mm from the hand frame origin with only a few-mm spread, so the
        # position head predicts a standardized offset from the train-set mean. Buffers are saved
        # in the checkpoint, so a reloaded model outputs millimetres without needing the manifest.
        self.register_buffer(
            "position_mean_mm", torch.tensor(position_mean_mm or [0.0, 0.0, 0.0], dtype=torch.float32)
        )
        self.register_buffer(
            "position_std_mm", torch.tensor(position_std_mm or [1.0, 1.0, 1.0], dtype=torch.float32)
        )

    def forward(
        self,
        right_rgb: torch.Tensor,
        left_rgb: torch.Tensor,
        gripper_opening_m: torch.Tensor,
        right_background_rgb: torch.Tensor | None = None,
        left_background_rgb: torch.Tensor | None = None,
        right_marker_flow: torch.Tensor | None = None,
        left_marker_flow: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        def normalized(image: torch.Tensor | None) -> torch.Tensor | None:
            if image is None:
                return None
            if not torch.is_floating_point(image):
                return image.float().div_(255.0)
            return image

        right_rgb = normalized(right_rgb)
        left_rgb = normalized(left_rgb)
        right_background_rgb = normalized(right_background_rgb)
        left_background_rgb = normalized(left_background_rgb)
        right_marker_flow = normalized(right_marker_flow)
        left_marker_flow = normalized(left_marker_flow)
        right = self.encoder(right_rgb, right_background_rgb, right_marker_flow)
        left = self.encoder(left_rgb, left_background_rgb, left_marker_flow)
        fused = torch.cat([right, left, gripper_opening_m.unsqueeze(-1)], dim=-1)
        latent = self.temporal(self.fusion(fused))
        pose = self.pose(latent)
        position_mm = pose[..., :3].float() * self.position_std_mm + self.position_mean_mm
        pose = torch.cat([position_mm, pose[..., 3:].float()], dim=-1)
        return {
            "slip_logit": self.slip_classification(latent).squeeze(-1),
            "slip_delta": self.slip_regression(latent),
            "pose": pose,
            "force": self.force(latent),
            "onset_logit": self.contact_onset(latent).squeeze(-1),
            "lost_logit": self.object_lost(latent).squeeze(-1),
            "latent": latent,
        }


def build_model(
    backbone_type: str = "small_cnn",
    in_resolution: int = 96,
    embed_dim: int = 128,
    temporal_dim: int = 128,
    temporal_type: str = "tcn",
    position_mean_mm: list[float] | None = None,
    position_std_mm: list[float] | None = None,
) -> ContactWorldModel:
    if backbone_type == "small_cnn":
        backbone = SmallTactileCNN(
            in_resolution=in_resolution, out_dim=embed_dim, in_channels=6
        )
    elif backbone_type == "sparsh":
        from .sparsh import load_sparsh_backbone

        backbone = load_sparsh_backbone(out_dim=embed_dim)
    else:
        raise ValueError(f"Unknown backbone_type={backbone_type!r}")
    return ContactWorldModel(
        backbone,
        embed_dim,
        temporal_dim=temporal_dim,
        temporal_type=temporal_type,
        position_mean_mm=position_mean_mm,
        position_std_mm=position_std_mm,
    )
