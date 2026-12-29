"""Held-out evaluation with threshold tuning confined to validation data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .losses import (
    SCALE_SLIP_ROTATION_DEG,
    SCALE_SLIP_TRANSLATION_MM,
    LossConfig,
    compute_losses,
)
from .model import quat_wxyz_to_rotmat, sixd_to_rotmat


def eval_context_frames(window_len: int) -> int:
    """Leading frames of each evaluation window used only as causal history, never scored.

    Evaluation windows overlap by exactly this many frames (see training.make_loaders), so every
    frame after an episode's first window is scored exactly once, and always with history -- as
    in deployment, where the model streams. Without this, the first frames of every window are
    predicted from zero history (slip alone needs ~5 frames) and depress/skew the metrics and the
    validation-chosen thresholds.
    """
    return min(8, window_len // 3)


def move_to_device(batch: dict, device: str) -> dict:
    return {
        key: value.to(device, non_blocking=True) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def forward_batch(model: torch.nn.Module, batch: dict) -> dict[str, torch.Tensor]:
    return model(
        batch["right_rgb"],
        batch["left_rgb"],
        batch["gripper_opening_m"],
        batch.get("right_background_rgb"),
        batch.get("left_background_rgb"),
        batch.get("right_marker_flow"),
        batch.get("left_marker_flow"),
    )


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader,
    device: str,
    loss_config: LossConfig,
    max_batches: int | None = None,
    use_amp: bool = True,
    score_from: int = 0,
) -> dict[str, np.ndarray | float]:
    model.eval()
    arrays: dict[str, list[np.ndarray]] = {}
    weighted_losses: dict[str, float] = {}
    window_count = 0
    amp_enabled = use_amp and str(device).startswith("cuda")
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = move_to_device(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            predictions = forward_batch(model, batch)
            total_loss, component_losses = compute_losses(predictions, batch, loss_config)
        n_windows = int(batch["slip_binary"].shape[0])
        window_count += n_windows
        for name, value in {"total": total_loss, **component_losses}.items():
            weighted_losses[name] = weighted_losses.get(name, 0.0) + value.item() * n_windows

        predicted_rotation = sixd_to_rotmat(predictions["pose"][..., 3:].float())
        target_rotation = quat_wxyz_to_rotmat(batch["relative_quat_wxyz"].float())
        cosine = ((predicted_rotation * target_rotation).sum((-2, -1)) - 1.0) / 2.0
        rotation_error = torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0)))
        force_target = torch.stack(
            [batch["right_normal_force_n"], batch["left_normal_force_n"]], dim=-1
        )
        values_to_collect = {
            "slip_probability": torch.sigmoid(predictions["slip_logit"].float()),
            "slip_target": batch["slip_binary"],
            "onset_probability": torch.sigmoid(predictions["onset_logit"].float()),
            "onset_target": batch["contact_onset"],
            "lost_probability": torch.sigmoid(predictions["lost_logit"].float()),
            "lost_target": batch["object_lost"],
            "translation_prediction_mm": predictions["slip_delta"][..., 0].float()
            * SCALE_SLIP_TRANSLATION_MM,
            "rotation_prediction_deg": predictions["slip_delta"][..., 1].float()
            * SCALE_SLIP_ROTATION_DEG,
            "translation_target_mm": batch["translation_delta_mm"],
            "rotation_target_deg": batch["rotation_delta_deg"],
            "slip_regression_mask": batch["slip_regression_mask"].float(),
            "position_absolute_error_mm": (
                predictions["pose"][..., :3] - batch["relative_pos_mm"]
            ).abs().mean(-1),
            "position_euclidean_error_mm": (
                predictions["pose"][..., :3] - batch["relative_pos_mm"]
            ).norm(dim=-1),
            "pose_rotation_error_deg": rotation_error,
            "pose_mask": batch["pose_mask"].float(),
            "force_absolute_error_n": (predictions["force"].float() - force_target).abs(),
        }
        for name, value in values_to_collect.items():
            arrays.setdefault(name, []).append(
                value[:, score_from:].detach().float().cpu().numpy()
            )
    model.train()
    result: dict[str, np.ndarray | float] = {
        name: np.concatenate(chunks, axis=0) for name, chunks in arrays.items()
    }
    result.update(
        {f"loss_{name}": value / max(window_count, 1) for name, value in weighted_losses.items()}
    )
    return result


def _binary_metrics(probability: np.ndarray, target: np.ndarray, threshold: float) -> dict:
    probability = probability.reshape(-1)
    target = target.reshape(-1).astype(bool)
    prediction = probability >= threshold
    true_positive = int((prediction & target).sum())
    false_positive = int((prediction & ~target).sum())
    false_negative = int((~prediction & target).sum())
    true_negative = int((~prediction & ~target).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    specificity = true_negative / max(true_negative + false_positive, 1)
    return {
        "threshold": float(threshold),
        "accuracy": (true_positive + true_negative) / max(len(target), 1),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
    }


def best_f1_threshold(probability: np.ndarray, target: np.ndarray) -> float:
    candidates = np.linspace(0.02, 0.98, 97)
    return float(max(candidates, key=lambda value: _binary_metrics(probability, target, value)["f1"]))


def tuned_binary_metrics(probability: np.ndarray, target: np.ndarray) -> dict:
    """Metrics at the F1-best threshold on this same data -- for model selection on validation,
    where a head can rank events well while being over/under-confident at the fixed 0.5."""
    return _binary_metrics(probability, target, best_f1_threshold(probability, target))


SELECTION_METRIC = "composite_v2_slip"


def composite_selection_score(summary: dict) -> tuple[float, dict]:
    """Lower is better. Each term is ~1 at a 'reasonable' level, so no output dominates:
    in-hand position / grasp-pose position (per 5 mm), in-hand rotation (per 5 deg), normal force
    (per 0.2 N), and 1 - F1 (threshold-tuned) for slip, object-lost, and grasp onset.

    The relabelled validation split has thousands of positive slip frames across all 50 held-out
    real episodes, so slip is now stable enough to participate in checkpoint selection. The raw
    validation loss is not used: it can be dominated by a rare-event head's confidence even when
    ranking quality and the physical regression metrics improve."""
    force = (summary["right_force_mae_n"] + summary["left_force_mae_n"]) / 2

    def value(key: str, fallback: float = 50.0) -> float:
        item = summary.get(key)
        return float(item) if item is not None else fallback

    terms = {
        "position": value("in_hand_position_error_mm") / 5.0,
        "rotation": value("in_hand_rotation_mae_deg") / 5.0,
        "grasp_position": value("grasp_pose_position_error_mm") / 5.0,
        "force": force / 0.2,
        "slip": 1.0 - summary["slip_tuned"]["f1"],
        "object_lost": 1.0 - summary["object_lost_tuned"]["f1"],
        "onset": 1.0 - summary["contact_onset_tuned"]["f1"],
    }
    return float(sum(terms.values())), terms


def validation_summary(collected: dict[str, np.ndarray | float]) -> dict:
    """summarize_predictions at 0.5 plus threshold-tuned event metrics and the composite score."""
    summary = summarize_predictions(collected, 0.5, 0.5, 0.5)
    for name, key in (("slip", "slip"), ("object_lost", "lost"), ("contact_onset", "onset")):
        summary[f"{name}_tuned"] = tuned_binary_metrics(
            np.asarray(collected[f"{key}_probability"]), np.asarray(collected[f"{key}_target"])
        )
    summary["selection_score"], summary["selection_terms"] = composite_selection_score(summary)
    summary["selection_metric"] = SELECTION_METRIC
    return summary


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float | None:
    mask = np.asarray(mask).reshape(-1).astype(bool)
    values = np.asarray(values).reshape(-1)
    return float(values[mask].mean()) if mask.any() else None


def summarize_predictions(
    collected: dict[str, np.ndarray | float],
    slip_threshold: float,
    onset_threshold: float,
    lost_threshold: float = 0.5,
) -> dict:
    force_error = np.asarray(collected["force_absolute_error_n"]).reshape(-1, 2)
    translation_error = np.abs(
        np.asarray(collected["translation_prediction_mm"]) - np.asarray(collected["translation_target_mm"])
    )
    rotation_delta_error = np.abs(
        np.asarray(collected["rotation_prediction_deg"]) - np.asarray(collected["rotation_target_deg"])
    )
    onset_mask = np.asarray(collected["onset_target"]) > 0.5
    summary = {
        key: float(value) for key, value in collected.items() if key.startswith("loss_")
    }
    summary.update(
        {
            "slip": _binary_metrics(
                np.asarray(collected["slip_probability"]),
                np.asarray(collected["slip_target"]),
                slip_threshold,
            ),
            "object_lost": _binary_metrics(
                np.asarray(collected["lost_probability"]),
                np.asarray(collected["lost_target"]),
                lost_threshold,
            ),
            "contact_onset": _binary_metrics(
                np.asarray(collected["onset_probability"]),
                np.asarray(collected["onset_target"]),
                onset_threshold,
            ),
            "slip_translation_mae_mm": _masked_mean(translation_error, collected["slip_regression_mask"]),
            "slip_rotation_mae_deg": _masked_mean(rotation_delta_error, collected["slip_regression_mask"]),
            "in_hand_position_mae_mm": _masked_mean(
                collected["position_absolute_error_mm"], collected["pose_mask"]
            ),
            "in_hand_position_error_mm": _masked_mean(
                collected["position_euclidean_error_mm"], collected["pose_mask"]
            ),
            "in_hand_rotation_mae_deg": _masked_mean(
                collected["pose_rotation_error_deg"], collected["pose_mask"]
            ),
            # Grasp pose = the in-hand pose head read out at the grasp-established frame.
            "grasp_pose_position_error_mm": _masked_mean(
                collected["position_euclidean_error_mm"], onset_mask
            ),
            "grasp_pose_rotation_error_deg": _masked_mean(
                collected["pose_rotation_error_deg"], onset_mask
            ),
            "grasp_pose_frames_scored": int(onset_mask.sum()),
            "right_force_mae_n": float(force_error[:, 0].mean()),
            "left_force_mae_n": float(force_error[:, 1].mean()),
        }
    )
    return summary


@torch.no_grad()
def evaluate_validation_and_test(
    model: torch.nn.Module,
    validation_loader,
    test_loader,
    device: str,
    loss_config: LossConfig,
    output_path: Path | None = None,
    use_amp: bool = True,
    score_from: int = 0,
) -> dict:
    validation = collect_predictions(
        model, validation_loader, device, loss_config, use_amp=use_amp, score_from=score_from
    )
    thresholds = {
        name: best_f1_threshold(
            np.asarray(validation[f"{name}_probability"]), np.asarray(validation[f"{name}_target"])
        )
        for name in ("slip", "onset", "lost")
    }
    test = collect_predictions(
        model, test_loader, device, loss_config, use_amp=use_amp, score_from=score_from
    )
    report = {
        "threshold_selection": "F1-maximized on validation only; test set untouched until final evaluation",
        "thresholds": thresholds,
        "validation": summarize_predictions(
            validation, thresholds["slip"], thresholds["onset"], thresholds["lost"]
        ),
        "test": summarize_predictions(
            test, thresholds["slip"], thresholds["onset"], thresholds["lost"]
        ),
    }
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2))
    return report
