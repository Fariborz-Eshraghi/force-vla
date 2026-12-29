"""Scale-aware, imbalance-aware multi-task objective."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from .model import quat_wxyz_to_rotmat, rotmat_to_6d

SCALE_POSITION_MM = 10.0
SCALE_ROTATION_6D = 0.5
SCALE_FORCE_N = 5.0
SCALE_SLIP_TRANSLATION_MM = 15.0
SCALE_SLIP_ROTATION_DEG = 15.0


@dataclass(frozen=True)
class LossConfig:
    slip_pos_weight: float = 1.0
    onset_pos_weight: float = 1.0
    lost_pos_weight: float = 1.0
    slip_classification_weight: float = 1.0
    slip_regression_weight: float = 0.5
    pose_weight: float = 1.0
    force_weight: float = 1.0
    onset_weight: float = 0.5
    lost_weight: float = 0.5

    @classmethod
    def from_manifest(cls, manifest: dict, max_pos_weight: float = 50.0) -> "LossConfig":
        train_stats = manifest["stats"]["train"]
        # Class prevalence comes from the current manifest. Onset remains one frame per episode,
        # so its uncapped positive weight can let a handful of frames dominate shared features;
        # capping still punishes the all-negative shortcut. Decision thresholds are chosen on
        # validation (evaluation.py) rather than assumed to be 0.5.
        return cls(
            slip_pos_weight=min(float(train_stats["slip_pos_weight"]), max_pos_weight),
            onset_pos_weight=min(float(train_stats["onset_pos_weight"]), max_pos_weight),
            lost_pos_weight=min(float(train_stats["object_lost_pos_weight"]), max_pos_weight),
        )

    def to_dict(self) -> dict:
        return asdict(self)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def compute_losses(
    predictions: dict[str, torch.Tensor], batch: dict, config: LossConfig
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    device = predictions["slip_logit"].device

    def bce(logit_key: str, target_key: str, pos_weight: float) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            predictions[logit_key].float(),
            batch[target_key],
            pos_weight=torch.tensor(pos_weight, device=device),
        )

    # Slip (in contact only) and object-lost are supervised on every frame: pre-contact,
    # stable holding, and post-release frames are all genuine negatives.
    slip_classification = bce("slip_logit", "slip_binary", config.slip_pos_weight)
    object_lost = bce("lost_logit", "object_lost", config.lost_pos_weight)
    onset = bce("onset_logit", "contact_onset", config.onset_pos_weight)

    # Continuous slip magnitude only while touching: once the cube has left the fingers the
    # hand-relative displacement grows to metres and says nothing about tactile slip.
    slip_target = torch.stack(
        [
            batch["translation_delta_mm"] / SCALE_SLIP_TRANSLATION_MM,
            batch["rotation_delta_deg"] / SCALE_SLIP_ROTATION_DEG,
        ],
        dim=-1,
    )
    slip_regression = _masked_mean(
        F.smooth_l1_loss(predictions["slip_delta"].float(), slip_target, reduction="none").mean(-1),
        batch["slip_regression_mask"],
    )

    # In-hand pose only where the object is actually in the hand (holding AND contact).
    target_rotation_6d = rotmat_to_6d(quat_wxyz_to_rotmat(batch["relative_quat_wxyz"]))
    predicted_position = predictions["pose"][..., :3]
    predicted_rotation_6d = predictions["pose"][..., 3:]
    position_error = F.smooth_l1_loss(
        predicted_position / SCALE_POSITION_MM,
        batch["relative_pos_mm"] / SCALE_POSITION_MM,
        reduction="none",
    ).mean(-1)
    rotation_error = F.smooth_l1_loss(
        predicted_rotation_6d / SCALE_ROTATION_6D,
        target_rotation_6d / SCALE_ROTATION_6D,
        reduction="none",
    ).mean(-1)
    pose = _masked_mean(position_error + rotation_error, batch["pose_mask"])

    force_target = torch.stack(
        [batch["right_normal_force_n"], batch["left_normal_force_n"]], dim=-1
    )
    force = F.smooth_l1_loss(
        predictions["force"].float() / SCALE_FORCE_N, force_target / SCALE_FORCE_N
    )

    losses = {
        "slip_cls": slip_classification,
        "slip_reg": slip_regression,
        "pose": pose,
        "force": force,
        "onset": onset,
        "lost": object_lost,
    }
    total = (
        config.slip_classification_weight * slip_classification
        + config.slip_regression_weight * slip_regression
        + config.pose_weight * pose
        + config.force_weight * force
        + config.onset_weight * onset
        + config.lost_weight * object_lost
    )
    return total, losses
