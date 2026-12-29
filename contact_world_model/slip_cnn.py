"""The simple slip CNN (SlipCNN01_Simple.ipynb) as the live slip detector for the safety filter.

Drop-in replacement for `safety_filter.ContactForecaster` (the multi-task Contact World Model):
`SlipCNNForecaster` takes the same 30 Hz tactile stream and returns the same per-tick `forecast`
dict that `ContactAwareSafetyFilter` reads. Only the slip probability is learned; the CNN has no
other heads, so the other two signals the filter uses are measured instead of predicted:

  slip_prob           the CNN on the last HISTORY_FRAMES tactile frames (t-4 .. t), exactly as
                      trained: both fingers' tactile RGB + marker-flow arrows, 96x96. A run whose
                      `config.json` sets `history_frames` (SlipCNN02: 2, frames t-1 .. t) uses that
                      many instead.
  lost_prob           1.0 once neither gel pad has touched anything (sensor contact mask) for
                      LOST_MIN_RUN_FRAMES frames, else 0.0 -- the object-lost label's own definition.
                      Use with `slip_cnn_filter_config`, which sets `lost_requires_holding` so it
                      only counts while the controller is holding (not while approaching).
  right/left_force_n  each finger's measured normal contact force -- the quantity the world
                      model's force head was trained to predict; the filter's force-spike rule
                      (which caps the extra critical-tier squeeze) keeps working on it.

`SlipCNN` must stay identical to SlipCNN01_Simple.ipynb's Cell 4 (weights are loaded strictly).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from .safety_filter import SafetyFilterConfig

from paths import SLIP_CNN_RESULTS_DIR

DEFAULT_RUN_DIR = SLIP_CNN_RESULTS_DIR / "simple_v2"
HISTORY_FRAMES = 5         # frames t-4 .. t: the window the slip label is measured over (simple_v2; a run's config.json may differ)
CHANNELS_PER_FRAME = 8     # right RGB (3) + right marker flow (1) + left RGB (3) + left marker flow (1)
RESOLUTION = 96            # training caches are 96x96 (contact_world_model.preprocessing)
LOST_MIN_RUN_FRAMES = 3    # same as contact_world_model.data's object-lost label
DROPOUT = 0.3


class SlipCNN(nn.Module):
    """Identical to SlipCNN01_Simple.ipynb Cell 4: 4 conv blocks -> average pool -> 1 logit."""

    def __init__(self, in_channels=CHANNELS_PER_FRAME * HISTORY_FRAMES, dropout=DROPOUT):
        super().__init__()

        def block(c_in, c_out):  # halves the image size
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.GroupNorm(8, c_out), nn.ReLU(inplace=True))

        self.features = nn.Sequential(block(in_channels, 32), block(32, 64), block(64, 128), block(128, 128))  # 96 -> 6
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):  # x: (batch, 40, 96, 96) uint8 -> one logit per sample
        return self.head(self.features(x.float() / 255.0)).squeeze(1)


def run_history_frames(run_dir: str | Path) -> int:
    """How many tactile frames the run's CNN takes: `history_frames` in its config.json, else HISTORY_FRAMES."""
    config = Path(run_dir) / "config.json"
    return int(json.loads(config.read_text()).get("history_frames", HISTORY_FRAMES)) if config.is_file() else HISTORY_FRAMES


def load_slip_cnn(run_dir: str | Path = DEFAULT_RUN_DIR, device: str | None = None) -> tuple[SlipCNN, dict]:
    """The run's kept weights (`best.pt`, lowest validation loss) and its test report, whose
    `threshold` was picked on validation. `model.history_frames` = the frames per input."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(run_dir)
    history_frames = run_history_frames(run_dir)
    model = SlipCNN(in_channels=CHANNELS_PER_FRAME * history_frames).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))  # strict: same architecture
    model.eval()
    model.history_frames = history_frames
    return model, json.loads((run_dir / "test_metrics.json").read_text())


@torch.no_grad()
def slip_logits(model: SlipCNN, x: torch.Tensor) -> torch.Tensor:
    """Logits for a (batch, 40, 96, 96) uint8 tensor in exact float32. The GPU's default TF32
    convolutions round differently for a batch of 1 (live) than for a full batch (evaluation) --
    up to ~3e-3 in the logit -- so they are switched off here: the same frames then give the
    same answer however they are batched."""
    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=False, allow_tf32=False):
        return model(x)


def _to_resolution(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.shape[:2] != (RESOLUTION, RESOLUTION):
        image = cv2.resize(image, (RESOLUTION, RESOLUTION), interpolation=cv2.INTER_AREA)  # as the caches
    return image.astype(np.uint8, copy=False)


def frame_channels(right_rgb, left_rgb, right_marker_flow, left_marker_flow) -> np.ndarray:
    """One tactile sample (HxWx3 RGB uint8 images, any size) -> the (8, 96, 96) uint8 frame the
    CNN was trained on, in SlipCNN01 Cell 3's channel order."""
    frame = np.empty((CHANNELS_PER_FRAME, RESOLUTION, RESOLUTION), dtype=np.uint8)
    frame[0:3] = _to_resolution(right_rgb).transpose(2, 0, 1)
    frame[3] = _to_resolution(right_marker_flow)[..., 1]  # the arrows are drawn in green
    frame[4:7] = _to_resolution(left_rgb).transpose(2, 0, 1)
    frame[7] = _to_resolution(left_marker_flow)[..., 1]
    return frame


class SlipCNNForecaster:
    """Live wrapper: push every 30 Hz tactile sample in capture order, read `forecast()` once
    per control tick, and `reset()` at the start of every rollout. Causal: the forecast at a
    tick uses only frames already pushed; before the run's history_frames frames exist, the first
    frame is repeated, exactly as training padded the start of each episode."""

    def __init__(self, run_dir: str | Path = DEFAULT_RUN_DIR, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.run_dir = Path(run_dir)
        self.model, self.test_report = load_slip_cnn(self.run_dir, self.device)
        self.threshold = float(self.test_report["threshold"])
        self.kept_epoch = self.test_report.get("best_epoch")
        self.history_frames = self.model.history_frames
        self.window_len = self.history_frames
        self.warmup_frames = self.history_frames
        self.reset()

    def reset(self) -> None:
        self._frames: list[np.ndarray] = []
        self._frames_seen = 0
        self._no_contact_run = 0
        self._contact = (None, None)
        self._force = (math.nan, math.nan)

    def push_frame(self, right_rgb, left_rgb, right_marker_flow, left_marker_flow, gripper_opening_m=None, *,
                   right_contact=None, left_contact=None, right_force_n=None, left_force_n=None) -> None:
        """Same positional arguments as `ContactForecaster.push_frame` (gripper opening is
        accepted but unused: the CNN sees only the tactile images). The keyword measurements
        drive `lost_prob` and the force fields; without them those stay 0 / NaN."""
        self._frames.append(frame_channels(right_rgb, left_rgb, right_marker_flow, left_marker_flow))
        if len(self._frames) > self.history_frames:
            self._frames.pop(0)
        self._frames_seen += 1
        if right_contact is not None or left_contact is not None:
            touching = bool(right_contact) or bool(left_contact)
            self._no_contact_run = 0 if touching else self._no_contact_run + 1
        self._contact = (right_contact, left_contact)
        self._force = (math.nan if right_force_n is None else float(right_force_n),
                       math.nan if left_force_n is None else float(left_force_n))

    def slip_logit(self) -> float | None:
        if not self._frames:
            return None
        frames = [self._frames[0]] * (self.history_frames - len(self._frames)) + self._frames
        x = torch.from_numpy(np.concatenate(frames, axis=0)[None]).to(self.device)  # (1, 8 x history_frames, 96, 96)
        return float(slip_logits(self.model, x)[0])

    def forecast(self) -> dict | None:
        """Latest per-tick forecast, or None before the first `push_frame`."""
        logit = self.slip_logit()
        if logit is None:
            return None
        return {
            "slip_prob": float(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))),
            "slip_logit": logit,
            "lost_prob": 1.0 if self._no_contact_run >= LOST_MIN_RUN_FRAMES else 0.0,
            "no_contact_frames": int(self._no_contact_run),
            "right_contact": self._contact[0],
            "left_contact": self._contact[1],
            "right_force_n": self._force[0],
            "left_force_n": self._force[1],
            "low_confidence": self._frames_seen < self.history_frames,
            "frames_seen": int(self._frames_seen),
        }


def slip_cnn_filter_config(run_dir: str | Path = DEFAULT_RUN_DIR, **overrides) -> SafetyFilterConfig:
    """The filter's slip tiers from the CNN's own validation-picked threshold, derived exactly as
    `SafetyFilterConfig.from_checkpoint` derives them for the world model (elevated = threshold,
    exit = threshold - 0.20, critical = threshold + 0.40). `lost_prob` is a 0/1 measurement, so
    its latch thresholds are 0.5, and it only counts while holding."""
    threshold = float(json.loads((Path(run_dir) / "test_metrics.json").read_text())["threshold"])
    config = SafetyFilterConfig(
        slip_enter_elevated=threshold,
        slip_exit=max(0.05, threshold - 0.20),
        slip_enter_critical=min(0.95, threshold + 0.40),
        lost_enter=0.5,
        lost_exit=0.5,
        lost_requires_holding=True,
    )
    for name, value in overrides.items():
        if not hasattr(config, name):
            raise AttributeError(f"SafetyFilterConfig has no field {name!r}")
        setattr(config, name, value)
    return config
