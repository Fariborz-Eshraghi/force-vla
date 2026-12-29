"""Contact-Aware Safety Filter: risk correction + action smoothing.

This is the block between the slow VLA's candidate action and the rest of the execution
stack in the PR-TactileVLA architecture diagram: it receives the slow OpenVLA-OFT policy's
"action proposal" (Openvla38_T3.ipynb, Cell P: `predict_action_chunk` /
`select_controller_action`) and the Contact World Model's "contact forecast"
(OpenVLA41_WorldModel.ipynb, Section 4: `contact_world_model.model.ContactWorldModel`,
`small_cnn` backbone, checkpoint `world_model_runs/v3/small_cnn_t4_slip2mm_earlystop/
tcn_best.pt`), and produces a "nominal target" -- a risk-corrected, smoothed action -- for
whatever executes it next (today: `adapt_openvla_action` -> `step_controller`; later: the
fast tactile reflex net).

Why rule-based, and why it needs no training
----------------------------------------------
Every signal this filter consumes -- slip probability, slip magnitude, per-finger normal
force, object-lost probability -- is already produced by the Contact World Model, which is
already trained and already well-calibrated (held-out test: slip F1 0.952, object-lost F1
0.917, at its own validation-tuned thresholds -- see `world_model_runs/v3/model_assessment_
2mm/heldout_comparison.json`). There is no missing perception problem here for a second
network to solve; what is missing is only a policy for *what to do* with an already-good
risk estimate, and that policy is naturally a small, auditable, deterministic rule set, not
another learned function fit to a few thousand simulated episodes. This mirrors two
standard designs for exactly this role:

  - Sha, "Using Simplicity to Control Complexity" (IEEE Software, 2001): the Simplex
    architecture -- a complex, high-performance controller (here, the slow VLA) is
    supervised by a simple, independently-verifiable safety controller (this filter) that
    can override it, rather than trusting the complex controller unconditionally.
  - Ames, Coogan, Egerstedt, Notomista, Sreenath & Tabuada, "Control Barrier Functions:
    Theory and Applications" (ECC, 2019): a safety *filter* minimally corrects a nominal
    action to keep the system inside a safe set, instead of learning a new policy.

The specific per-tier rules below -- stop translating and bias the gripper closed the
moment slip is detected, but don't try to out-squeeze a sudden external force -- follow the
human precision-grip control law: grip force is modulated in response to detected slip
while the reaching/carrying motion itself is what gets suppressed (Johansson & Westling,
"Roles of glabrous skin receptors and sensorimotor memory in automatic control of precision
grip when lifting rougher or more slippery objects", Experimental Brain Research, 1984),
the same principle later used directly in tactile-reflex grasp controllers, e.g. Romano,
Hsiao, Niemeyer, Chitta & Kuchenbecker, "Human-Inspired Robotic Grasp Control With Tactile
Sensing" (IEEE T-RO, 2011).

What "calibration" (this filter's version of training) means is explained at the bottom of
this module, next to the helpers for doing it.

Swappable perception (2026-10-14): the filter only reads a per-tick `forecast` dict. Besides
`ContactForecaster` below, `slip_cnn.SlipCNNForecaster` provides one from the single-purpose
slip CNN of SlipCNN01_Simple.ipynb: slip from the CNN, object-lost and per-finger force
MEASURED (pad contact, contact force) instead of predicted -- use it with
`slip_cnn.slip_cnn_filter_config`, which sets `lost_requires_holding`.

A note on "forecast": the Contact World Model is a *state estimator*, not an
action-conditioned forward model
-----------------------------------------------------------------------------------------
The diagram's box says the predictive model "forecasts Z_{t+1}, force trend, slip risk,
deformation risk". What is actually trained (OpenVLA41_WorldModel.ipynb Section 4) infers
the *current* physical state (is it slipping right now, how hard is each finger pressing,
where is the object relative to the hand, has it been dropped) from a causal window of past
tactile frames -- it does not take a candidate action as input, so it cannot answer "what
would happen if I ran this specific action". Practically this is still exactly what this
filter needs (the same way a human fingertip's afferents report "this is starting to slip"
before vision does), and re-running it every control tick on the live stream makes it a
leading indicator relative to the slow 2-5 Hz VLA loop even without being action-conditioned.
`ContactForecaster.forecast()["low_confidence"]` flags the first ~0.27 s of an episode
(fewer than `eval_context_frames(window_len)` real frames buffered), where there has not
been a grasp yet anyway. A true action-conditioned one-step latent forecast (an actual
world MODEL, closing the loop the diagram draws) is future work, not implemented here -- see
"Level 2" in the calibration section below for the closest thing to it that would actually
be worth training.

A note on force as a signal
------------------------------
Scanning 60 real T3/baseline demos' own cached labels (`contact_world_model.data.
derive_targets`), the mean per-finger normal force during *stable* holding (contact, held,
not slipping) is 1.62-2.18 N (1st-99th percentile) and during *slipping* frames it is
1.60-1.85 N up to the 90th percentile -- i.e. the static force level barely separates slip
from stable holding in this simulation; grip force tracks the commanded gripper closure
far more than it tracks whether the object is currently slipping. Only at the 99th
percentile does slip-frame force jump to ~12 N, which lines up almost exactly with Cell P's
own scripted external-perturbation range (`SLIP_PERTURBATION_FORCE_RANGE_N = (3.0, 12.0)`)
-- i.e. a force *spike* is a real, usable signal (it says "something just hit the object"),
but a force *floor* ("squeeze harder whenever force is low") is not supported by this data
and is deliberately not one of the rules below.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch

from .evaluation import eval_context_frames
from .preprocessing import CACHE_RESOLUTION
from .training import load_trained_model
from .velocity_space import (
    VelocityResidual,
    cartesian_to_spherical,
    delta_from_velocity,
    spherical_to_cartesian,
    velocity_from_delta,
    wrap_angle,
)

HOLDING_MODES = frozenset({"closed_hold", "lift_bootstrap", "carrying"})
ACTION_DIM = 7  # dx, dy, dz (m), rx, ry, rz (world-frame rotation vector, rad), gripper_open_fraction

__all__ = [
    "ContactForecaster",
    "SafetyFilterConfig",
    "RiskState",
    "ContactAwareSafetyFilter",
    "SlipGripFilter",
    "evaluate_filter_config",
    "random_search_calibrate",
]


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


# =============================================================================================
# 1. Streaming wrapper around the trained Contact World Model
# =============================================================================================


class ContactForecaster:
    """Turns the live dual-GelSight/FOTS stream into one contact forecast per tick.

    Wraps the already-trained `ContactWorldModel` for online use: maintains the rolling
    `window_len`-frame buffer it was trained on (see `contact_world_model.data.
    WorldModelWindowDataset`) and returns just the last ("now") frame of its five task
    heads, decoded into plain floats. Frames are pushed in capture order; call `reset()` at
    the start of every new episode/rollout.
    """

    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.train_config, self.loss_config = load_trained_model(
            Path(checkpoint_path), self.device
        )
        self.window_len = int(self.train_config.window_len)
        self.warmup_frames = eval_context_frames(self.window_len)
        self._image_keys = ("right_rgb", "left_rgb", "right_marker_flow", "left_marker_flow")
        self.reset()

    def reset(self) -> None:
        self._frames: dict[str, list[np.ndarray]] = {key: [] for key in self._image_keys}
        self._gripper: list[float] = []
        self._right_bg: np.ndarray | None = None
        self._left_bg: np.ndarray | None = None

    def push_frame(
        self,
        right_rgb: np.ndarray,
        left_rgb: np.ndarray,
        right_marker_flow: np.ndarray,
        left_marker_flow: np.ndarray,
        gripper_opening_m: float,
    ) -> None:
        """One 30 Hz FOTS tactile sample. Images: HxWx3 uint8 (any H, W; resized to the
        model's CACHE_RESOLUTION x CACHE_RESOLUTION training resolution if needed).
        `gripper_opening_m` is the measured per-finger opening in metres, matching
        `contact_world_model.preprocessing`'s `gripper_opening_m` field."""
        frames = {
            "right_rgb": right_rgb,
            "left_rgb": left_rgb,
            "right_marker_flow": right_marker_flow,
            "left_marker_flow": left_marker_flow,
        }
        for key, frame in frames.items():
            frame = np.asarray(frame)
            if frame.shape[:2] != (CACHE_RESOLUTION, CACHE_RESOLUTION):
                frame = cv2.resize(
                    frame, (CACHE_RESOLUTION, CACHE_RESOLUTION), interpolation=cv2.INTER_AREA
                )
            if frame.dtype != np.uint8:
                frame = frame.astype(np.uint8)
            buffer = self._frames[key]
            buffer.append(frame)
            if len(buffer) > self.window_len:
                buffer.pop(0)
        self._gripper.append(float(gripper_opening_m))
        if len(self._gripper) > self.window_len:
            self._gripper.pop(0)
        if self._right_bg is None:
            # First frame of the episode approximates the sensor's own no-contact
            # calibration image, matching WorldModelWindowDataset's `background()`.
            self._right_bg = self._frames["right_rgb"][0].copy()
            self._left_bg = self._frames["left_rgb"][0].copy()

    @torch.no_grad()
    def forecast(self) -> dict | None:
        """Latest per-tick forecast, or None before the first `push_frame`."""
        n = len(self._frames["right_rgb"])
        if n == 0:
            return None
        pad = self.window_len - n

        def windowed(key: str) -> torch.Tensor:
            values = self._frames[key]
            if pad > 0:
                values = [values[0]] * pad + values  # left-pad by repeating frame 0, causal
            array = np.stack(values, axis=0)  # (T, H, W, 3) uint8
            tensor = torch.from_numpy(array).permute(0, 3, 1, 2)  # (T, 3, H, W)
            return tensor.unsqueeze(0).to(self.device)  # (1, T, 3, H, W)

        gripper = self._gripper
        if pad > 0:
            gripper = [gripper[0]] * pad + gripper
        gripper_t = torch.tensor(gripper, dtype=torch.float32, device=self.device).unsqueeze(0)
        right_bg = torch.from_numpy(self._right_bg).permute(2, 0, 1).unsqueeze(0).to(self.device)
        left_bg = torch.from_numpy(self._left_bg).permute(2, 0, 1).unsqueeze(0).to(self.device)

        out = self.model(
            windowed("right_rgb"),
            windowed("left_rgb"),
            gripper_t,
            right_bg,
            left_bg,
            windowed("right_marker_flow"),
            windowed("left_marker_flow"),
        )
        last = {k: v[0, -1].detach().float().cpu().numpy() for k, v in out.items() if k != "latent"}
        return {
            "slip_prob": _sigmoid(float(last["slip_logit"])),
            "slip_translation_mm": float(last["slip_delta"][0]),
            "slip_rotation_deg": float(last["slip_delta"][1]),
            "right_force_n": float(last["force"][0]),
            "left_force_n": float(last["force"][1]),
            "lost_prob": _sigmoid(float(last["lost_logit"])),
            "onset_prob": _sigmoid(float(last["onset_logit"])),
            "in_hand_pose": last["pose"],  # xyz mm + 6D rotation; logging/review, not used below
            "low_confidence": n < self.warmup_frames,
        }


# =============================================================================================
# 2. Rule-based risk correction + action smoothing
# =============================================================================================


@dataclass
class SafetyFilterConfig:
    """Every field here is a calibration knob, not a learned parameter -- see the
    calibration helpers at the bottom of this module for how to set them from data."""

    control_horizon_s: float = 0.1  # fixed control-tick duration (s). `filter()` uses this
    # only to convert this tick's raw position/orientation delta into a reference Cartesian
    # velocity and back (see `velocity_space.py`) -- it does not change any tier threshold or
    # scale below. MUST match the executing loop's own control period (e.g. the notebook's
    # CONTROL_HORIZON_S, which is 0.1/CONTROL_RATE_SCALE_FACTOR, not always exactly 0.1); Cell
    # SF1 sets this explicitly after constructing the config for that reason.

    # Slip-risk tiers. Hysteresis (enter high on a rising edge, exit only once well below)
    # so a probability hovering near one threshold doesn't chatter the correction on/off.
    slip_enter_elevated: float = 0.45  # default = this checkpoint's own F1-optimal val. threshold
    slip_enter_critical: float = 0.85  # sustained high-confidence risk, not just the F1-optimal
    # classification threshold -- see the 2026-09-29 recalibration note below `holding_modes`.
    slip_exit: float = 0.25  # hysteresis floor, shared by both tiers

    # Object-lost is a separate latch, not a worse slip tier (see `update_risk`).
    lost_enter: float = 0.25  # default = this checkpoint's own F1-optimal val. threshold
    lost_exit: float = 0.12
    # True when `lost_prob` is a MEASURED no-contact signal (slip_cnn.SlipCNNForecaster) rather
    # than the world model's learned one: "no pad touches anything" is then also true while
    # approaching or after release, so it may only count as "object lost" while the controller
    # is holding -- the object-lost label's own definition. The world model learned that
    # condition itself, hence False (unchanged behavior) by default.
    lost_requires_holding: bool = False

    # Force-spike / external-perturbation detector -- NOT a "squeeze harder when force is
    # low" rule. See the module docstring: static force level barely separates slip from
    # stable holding in this data; a fast spike/jump does.
    force_spike_n: float = 3.5
    force_jump_n: float = 1.5
    force_trend_window: int = 5  # ticks of history kept for the trend/jump estimate

    # Per-tier action shaping: how much of the candidate translation/rotation survives, and
    # how heavily it is exponentially smoothed against the filter's own previous output.
    #
    # Two rounds of recalibration against real 19- and 20-pair paired closed-loop comparisons
    # (OpenVLA42_SafetyFilter.ipynb), both on 2026-09-29:
    #   v1 (0.40/0.60/0.35, 0.0/0.15/0.15, slip_enter_critical=0.70): success 68% -> 16%,
    #   10/19 flipped success->failure, 0 the other way.
    #   v2 (0.75/0.85/0.60, 0.45/0.50/0.50, slip_enter_critical=0.85): better but still net
    #   negative -- success 65% -> 40%, 5/20 flipped success->failure, 0 the other way. Every
    #   one of those 5 was the filtered run hitting the exact MAX_EXECUTED_ACTIONS budget on a
    #   corner baseline finished quickly and cleanly; the longest sustained elevated/critical
    #   burst behind each was only 1.3-2.0 s. So the mechanism isn't magnitude of damping per
    #   tick, it's that ANY translation slowdown directly consumes Cell P's fixed wall-clock
    #   step budget (closed-loop control compensates a scaled-down step with another step, at
    #   a fixed 10 Hz), and this policy's margin under that budget is thinner than it looks.
    #   Across BOTH rounds (39 paired rollouts total), the filter never once turned a failure
    #   into a success -- only ever neutral-to-worse -- while the GRIPPER-side reaction
    #   (ratchet, close_nudge) costs no step budget at all and was never implicated in a
    #   regression. v3 (this version) acts on that evidence: motion damping is reduced to a
    #   near-pass-through nudge (never the primary mechanism), and the gripper ratchet +
    #   object-lost freeze (still instant, still separately validated as rare: 12/4201 ticks
    #   across v1) carry the actual safety responsibility. If v3 still regresses, the
    #   conclusion is not "tune further" but that this OFT policy's own implicit slip recovery
    #   already dominates what a reactive motion filter can add for this task, and the
    #   calibration section below (Level 1/2) should shift from tuning these constants to
    #   re-examining whether motion damping belongs in this filter at all. Re-validate with the
    #   same notebook before trusting a further change either way.
    #
    # v4 (2026-09-29, this version): v3 was no longer a net regression (65%->60%, 1/20 flips)
    # but still hadn't rescued a single failure across 59 paired rollouts. Watched all 20 v3
    # filtered rollouts (gallery + per-corner video, Cell SF5V) and traced the 8 remaining
    # failures individually: 6 of 8 are a sudden, one-tick drop -- slip_prob=1.000 and normal
    # force a healthy ~1.5-2 N for many ticks, then in a SINGLE tick both forces collapse to
    # ~0 N and lost_prob jumps to 0.85-0.99. force_spike fires (if at all) only AT that same
    # tick, too late to react to. Tested and REJECTED "sustained critical duration predicts an
    # upcoming drop": the 6 drops' longest critical run beforehand was 6-11 ticks, but
    # successful rollouts routinely sustain critical for LONGER (11-17 ticks) without dropping
    # -- duration alone does not separate them. What does: (1) the 6 drops' per-rollout
    # randomized torsional friction (SLIP_TORSIONAL_FRICTION_RANGE) averaged 0.041 (all <=
    # 0.063); non-dropping rollouts averaged 0.071 -- i.e. drops cluster heavily in the
    # low-friction draws. (2) At the exact tick before every one of the 6 drops, the candidate
    # action's rotation component was modest but never zero (0.76-1.97 deg), while its
    # translation component varied widely (5-25 mm) with no such pattern. Physically: torque
    # capacity at the gel/cube interface is (torsional friction coefficient) x (normal force);
    # rotation is what spends that torque budget, translation mostly does not. Since this
    # filter cannot observe the hidden per-rollout friction draw directly, the two responses
    # available are (a) spend far less of the torque budget by suppressing ROTATION hard once
    # risk is elevated/critical -- cheap, since rotation is a fine correction, not what drives
    # forward progress against the step budget -- and (b) raise the normal-force side of that
    # same product with a larger bounded gripper squeeze. Translation is left alone: it was
    # not implicated here and any further cut re-risks the v2 time-budget failure mode.
    #
    # v5 (2026-09-29): v4's 0.65/0.25 rotation scales were tested and were too strong. Checked
    # directly (rollout dirs are overwritten per label each run, so this was read from v4's own
    # fresh logs, not archived v3 data): object_lost was fully eliminated at 2 of the 6 target
    # corners (0, 12) and reduced at a 3rd (3: 3 ticks -> 1) -- so the mechanism is real and
    # rotation suppression does prevent some drops. But overall v4 was worse than v3 (success
    # 65%->50% vs v3's 65%->60%; 3 regressions [4, 7, 15] vs v3's 1 [7]) because two corners
    # that were never drop cases (4, 15, both perturbation_applied=False, previously clean fast
    # successes) newly timed out -- 0.25 suppressed *routine* rotation corrections needed for
    # ordinary reorientation, not just the risky ones, and that cost enough step-budget to blow
    # MAX_EXECUTED_ACTIONS on corners that did not need saving. v5 tried a midpoint (0.85/0.55)
    # instead of an endpoint -- and landed at the SAME 65%->50% success rate as v4, just with a
    # different regression set [7, 15, 18]: corner 4 was rescued, but 18 (fine in both v3 and
    # v4) newly broke. Tested three points on this one dial now (v3: 0.80, v5: 0.55, v4: 0.25)
    # and the relationship is not monotonic or smooth -- v3's endpoint remains the best result
    # of all three. Conclusion: a single GLOBAL rotation-scale constant cannot separate "this
    # rotation is necessary for this corner's own task progress" from "this rotation is what's
    # about to cause a torsional slip" -- that distinction depends on the specific corner's
    # hidden friction draw and trajectory, which this filter's state-only signal (tier + force)
    # does not carry. Reverted to v3's values below, the best of five configurations tested
    # (65%->60%, 1/20 regressions, 0/79 total paired rollouts ever rescued by any version).
    # Further improvement on this specific failure mode likely needs a genuinely different
    # mechanism (e.g. an action-conditioned forecast that can ask "would THIS candidate
    # rotation, right now, exceed grip torque" instead of a reactive threshold on state alone)
    # rather than more tuning of this constant -- see the module docstring's note on why an
    # action-conditioned forecaster was deliberately out of scope until this evidence existed.
    nominal_translation_scale: float = 1.0
    nominal_rotation_scale: float = 1.0
    nominal_ema_alpha: float = 0.70
    elevated_translation_scale: float = 0.6  # v6 (user-requested, 2026-10-01): aggressive again,
    elevated_rotation_scale: float = 0.6  # untested combination -- more cut on both axes than
    elevated_ema_alpha: float = 0.6  # v2 (0.75/0.85) used; re-validate with the deep-dive/20-pair run.
    critical_translation_scale: float = 0.4  # v6: close to v1's hard stop (0.0) on translation,
    critical_rotation_scale: float = 0.4  # and well past v4's 0.25 (already found too strong) on rotation.
    critical_ema_alpha: float = 0.4
    object_lost_ema_alpha: float = 1.0  # no smoothing carry-over: stop reaching *now*, not
    # over several ticks -- once the object is confirmed gone there is nothing left to
    # protect by easing into the stop the way a still-held object would need. Unchanged since
    # v2 -- object-lost itself was never the failure mode found; what leads INTO it was.

    # Gripper ratchet: generalizes Cell P's `capped_grip_fraction` (which locks once the
    # *finger position* plateaus) to also lock once *tactile slip risk* rises -- either
    # condition means "don't let this grip loosen again this hold".
    critical_close_nudge: float = 0.03  # reverted to v3 -- the v4/v5 increase to 0.07 was never
    # isolated from the rotation-scale change it shipped alongside, and v3 remains the best
    # verified result, so this reverts fully rather than leaving an untested combination live.
    holding_modes: frozenset = HOLDING_MODES  # frozenset is immutable; safe as a dataclass default

    @classmethod
    def from_checkpoint(
        cls, checkpoint_dir: str | Path, run_name: str = "new_cnn_T4_20ep_best"
    ) -> SafetyFilterConfig:
        """Seeds slip_enter_elevated / lost_enter (and the exit/critical margins derived
        from them) from the checkpoint's own validation-tuned thresholds instead of picking
        them independently of how the Contact World Model was actually calibrated. Falls
        back to the dataclass defaults if no comparison file is found."""
        checkpoint_dir = Path(checkpoint_dir)
        candidates = sorted(checkpoint_dir.glob("validation_comparison*.json"))
        if not candidates:
            return cls()
        comparison = json.loads(candidates[-1].read_text())
        run = comparison.get(run_name) or next(iter(comparison.values()))
        config = cls()
        if "slip_tuned" in run:
            config.slip_enter_elevated = float(run["slip_tuned"]["threshold"])
            config.slip_exit = max(0.05, config.slip_enter_elevated - 0.20)
            config.slip_enter_critical = min(0.95, config.slip_enter_elevated + 0.40)
        if "object_lost_tuned" in run:
            config.lost_enter = float(run["object_lost_tuned"]["threshold"])
            config.lost_exit = max(0.02, config.lost_enter - 0.13)
        return config


@dataclass
class RiskState:
    tier: str  # "nominal" | "elevated" | "critical"
    object_lost: bool
    force_spike: bool
    slip_prob: float
    lost_prob: float
    force_trend_n_s: float
    low_confidence: bool


class ContactAwareSafetyFilter:
    """Rule-based Contact-Aware Safety Filter: risk correction + action smoothing.

    See the module docstring for the design rationale and literature. Usage (Cell P):

        action, horizon_idx, raw_gripper = select_controller_action(action_chunk)
        action, safety_report = safety_filter.filter(action, forecast, CONTROLLER_STATE["mode"])
        raw, clipped, qpos_target, ... = adapt_openvla_action(action)

    `forecast` is `ContactForecaster.forecast()`'s return value for the current tick.
    Everything downstream of this call (per-step magnitude clipping, approach/carry gains,
    IK, the finger-plateau gripper lock) is untouched -- this only reshapes the proposal
    that feeds it, matching the diagram's "action proposal" -> "nominal target" arrow.
    """

    def __init__(self, config: SafetyFilterConfig | None = None):
        self.config = config or SafetyFilterConfig()
        self.reset()

    def reset(self) -> None:
        """Call once per new episode/rollout (and it is called automatically on every
        controller-mode change -- see `filter` -- since e.g. a fresh "open" approach must
        not inherit smoothing/ratchet state left over from the previous "carrying" hold)."""
        self._slip_tier = "nominal"
        self._lost = False
        self._force_history: list[float] = []
        self._smoothed_translation_velocity = np.zeros(3, dtype=np.float64)
        self._smoothed_rotation_velocity = np.zeros(3, dtype=np.float64)
        self._last_gripper_applied: float | None = None
        self._last_mode: str | None = None

    # -- risk state ------------------------------------------------------------------------
    def update_risk(self, forecast: dict, controller_mode: str | None = None) -> RiskState:
        """`controller_mode` is needed only when `config.lost_requires_holding` is set (pass
        it from both the filtered and the baseline path so they score risk identically)."""
        cfg = self.config
        slip_prob = float(forecast["slip_prob"])
        lost_prob = float(forecast["lost_prob"])

        if self._slip_tier == "nominal" and slip_prob >= cfg.slip_enter_elevated:
            self._slip_tier = "critical" if slip_prob >= cfg.slip_enter_critical else "elevated"
        elif self._slip_tier == "elevated":
            if slip_prob >= cfg.slip_enter_critical:
                self._slip_tier = "critical"
            elif slip_prob < cfg.slip_exit:
                self._slip_tier = "nominal"
        elif self._slip_tier == "critical" and slip_prob < cfg.slip_enter_elevated:
            self._slip_tier = "elevated" if slip_prob >= cfg.slip_exit else "nominal"

        # Object-lost is its own latch: dropping the object mid-carry isn't "worse slip",
        # it's a different failure this filter cannot fix by slowing down -- only by
        # holding still and flagging it (see `filter`).
        self._lost = lost_prob >= (cfg.lost_exit if self._lost else cfg.lost_enter)
        if cfg.lost_requires_holding and controller_mode not in cfg.holding_modes:
            self._lost = False

        mean_force = 0.5 * (float(forecast["right_force_n"]) + float(forecast["left_force_n"]))
        self._force_history.append(mean_force)
        if len(self._force_history) > cfg.force_trend_window:
            self._force_history.pop(0)
        force_trend, force_jump = 0.0, 0.0
        if len(self._force_history) >= 2:
            span = len(self._force_history) - 1
            force_trend = (self._force_history[-1] - self._force_history[0]) / span
            force_jump = self._force_history[-1] - self._force_history[-2]
        force_spike = mean_force > cfg.force_spike_n or abs(force_jump) > cfg.force_jump_n

        low_confidence = bool(forecast.get("low_confidence", False))
        if self._lost:
            tier = "critical"
        elif low_confidence:
            tier = "elevated"  # cautious default during the ~0.27 s cold-start warm-up
        else:
            tier = self._slip_tier

        return RiskState(
            tier=tier,
            object_lost=self._lost,
            force_spike=force_spike,
            slip_prob=slip_prob,
            lost_prob=lost_prob,
            force_trend_n_s=force_trend,
            low_confidence=low_confidence,
        )

    # -- velocity-space residual -------------------------------------------------------------
    def _compute_velocity_residual(
        self,
        risk: RiskState,
        translation_scale: float,
        rotation_scale: float,
        rho_v: float, theta_v: float, phi_v: float,
        rho_w: float, theta_w: float, phi_w: float,
    ) -> VelocityResidual:
        """Stage 1 (this module): a pure MAGNITUDE residual on the reference velocity's
        spherical radius, using exactly the same per-tier `translation_scale`/`rotation_scale`
        the filter has always used -- it carries no directional information because the
        rule-based tier/mode logic above has none to give it (reactive, not predictive). This
        is the single, isolated extension point for a future Stage-2 directional residual
        (e.g. biasing away from an observed slip direction via a learned/predictive signal);
        `risk` is accepted but unused here for exactly that reason -- do not invent a
        physically arbitrary direction in the meantime."""
        del risk  # Stage-1: unused; kept so a Stage-2 override has the signal available
        return VelocityResidual(
            d_rho_v=rho_v * (translation_scale - 1.0), d_theta_v=0.0, d_phi_v=0.0,
            d_rho_w=rho_w * (rotation_scale - 1.0), d_theta_w=0.0, d_phi_w=0.0,
        )

    # -- action correction -------------------------------------------------------------------
    def filter(
        self, action: np.ndarray, forecast: dict, controller_mode: str
    ) -> tuple[np.ndarray, dict]:
        """`action`: raw 7D policy output [dx, dy, dz, rx, ry, rz, gripper_open_fraction]
        for horizon 0, in the same units `select_controller_action` hands to
        `adapt_openvla_action` (see class docstring for the exact call site).

        The correction happens in 6-DOF Cartesian velocity space, not on the delta directly:
        the per-tick translation/rotation delta is converted to a reference velocity (delta /
        control_horizon_s), decomposed into spherical coordinates (magnitude + two angles,
        independently for translation and rotation), corrected by a residual there, converted
        back to Cartesian, EMA-smoothed, and converted back to a delta for the return value --
        following the reference-velocity + residual-trajectory-modulation structure of Nazari
        et al. 2025 (see module docstring), without any of that paper's learned/predictive
        machinery. `adapt_openvla_action` downstream is unaffected: it still receives a 7D
        delta in the same units as before."""
        cfg = self.config
        if controller_mode != self._last_mode:
            self._smoothed_translation_velocity[:] = 0.0
            self._smoothed_rotation_velocity[:] = 0.0
            self._last_gripper_applied = None
            self._last_mode = controller_mode

        risk = self.update_risk(forecast, controller_mode)
        action = np.asarray(action, dtype=np.float64).reshape(ACTION_DIM).copy()
        translation, rotation, gripper = action[:3], action[3:6], action[6]
        in_holding_mode = controller_mode in cfg.holding_modes

        if risk.object_lost:
            translation_scale, rotation_scale, alpha = 0.0, 0.0, cfg.object_lost_ema_alpha
        elif not in_holding_mode:
            # Slip/force risk is only meaningful once something is actually being held.
            # Outside closed_hold/lift_bootstrap/carrying (e.g. still approaching, or
            # closing/opening the gripper, where adapt_openvla_action ignores pose deltas
            # anyway) damping translation only slows or blocks the robot from ever reaching
            # the object, so pass the action through unchanged regardless of tier. Added in
            # the 2026-09-29 recalibration (see the note above `holding_modes`).
            translation_scale = cfg.nominal_translation_scale
            rotation_scale = cfg.nominal_rotation_scale
            alpha = cfg.nominal_ema_alpha
        elif risk.tier == "critical":
            translation_scale = cfg.critical_translation_scale
            rotation_scale = cfg.critical_rotation_scale
            alpha = cfg.critical_ema_alpha
        elif risk.tier == "elevated":
            translation_scale = cfg.elevated_translation_scale
            rotation_scale = cfg.elevated_rotation_scale
            alpha = cfg.elevated_ema_alpha
        else:
            translation_scale = cfg.nominal_translation_scale
            rotation_scale = cfg.nominal_rotation_scale
            alpha = cfg.nominal_ema_alpha

        dt = cfg.control_horizon_s
        v_ref = velocity_from_delta(translation, dt)
        w_ref = velocity_from_delta(rotation, dt)
        rho_v, theta_v, phi_v = cartesian_to_spherical(v_ref)
        rho_w, theta_w, phi_w = cartesian_to_spherical(w_ref)

        residual = self._compute_velocity_residual(
            risk, translation_scale, rotation_scale, rho_v, theta_v, phi_v, rho_w, theta_w, phi_w,
        )
        scaled_translation_velocity = spherical_to_cartesian(
            rho_v + residual.d_rho_v,
            wrap_angle(theta_v + residual.d_theta_v),
            float(np.clip(phi_v + residual.d_phi_v, 0.0, np.pi)),
        )
        scaled_rotation_velocity = spherical_to_cartesian(
            rho_w + residual.d_rho_w,
            wrap_angle(theta_w + residual.d_theta_w),
            float(np.clip(phi_w + residual.d_phi_w, 0.0, np.pi)),
        )
        self._smoothed_translation_velocity = (
            alpha * scaled_translation_velocity + (1 - alpha) * self._smoothed_translation_velocity
        )
        self._smoothed_rotation_velocity = (
            alpha * scaled_rotation_velocity + (1 - alpha) * self._smoothed_rotation_velocity
        )
        corrected_translation = delta_from_velocity(self._smoothed_translation_velocity, dt)
        corrected_rotation = delta_from_velocity(self._smoothed_rotation_velocity, dt)

        gripper_out = float(gripper)
        if in_holding_mode and risk.tier in ("elevated", "critical") and not risk.object_lost:
            if self._last_gripper_applied is not None:
                gripper_out = min(gripper_out, self._last_gripper_applied)  # ratchet: never re-open
            if risk.tier == "critical" and not risk.force_spike:
                # Bounded extra squeeze, skipped during a force spike/external shove, where
                # squeezing harder does not help -- see the module docstring's force analysis.
                gripper_out = max(0.0, gripper_out - cfg.critical_close_nudge)
        self._last_gripper_applied = gripper_out if in_holding_mode else None

        corrected = np.concatenate([corrected_translation, corrected_rotation, [gripper_out]])
        info = {
            "risk": risk,
            "translation_scale": translation_scale,
            "rotation_scale": rotation_scale,
            "ema_alpha": alpha,
            "gripper_ratchet_applied": gripper_out != float(gripper),
            "raw_action": action,
            "corrected_action": corrected,
            "reference_velocity": np.concatenate([v_ref, w_ref]),
            "corrected_velocity": np.concatenate(
                [self._smoothed_translation_velocity, self._smoothed_rotation_velocity]
            ),
            "velocity_residual": residual,
        }
        return corrected, info

    def filter_chunk(
        self, action_chunk: np.ndarray, forecast: dict, controller_mode: str
    ) -> tuple[np.ndarray, dict]:
        """Applies `filter` to horizon 0 (the only horizon Cell P currently executes -- see
        `select_controller_action`) and, for future use if `ACTIONS_PER_CHUNK` is ever
        raised above 1, applies only horizon 0's scale/smoothing terms to the remaining
        horizons (never the stateful gripper ratchet, which only makes sense for an action
        about to be physically applied right now). Deliberately stays on this raw-delta
        multiplicative path rather than the velocity-space correction `filter` now uses
        internally: `info["translation_scale"]`/`info["rotation_scale"]` are plain scalars
        unaffected by that refactor, and these un-executed lookahead horizons don't need
        (and currently can't get, since they're never applied) the stateful EMA."""
        action_chunk = np.asarray(action_chunk, dtype=np.float64)
        corrected0, info = self.filter(action_chunk[0], forecast, controller_mode)
        scale = np.array([info["translation_scale"]] * 3 + [info["rotation_scale"]] * 3 + [1.0])
        corrected = action_chunk.copy()
        corrected[0] = corrected0
        corrected[1:] = action_chunk[1:] * scale
        return corrected, info


class SlipGripFilter(ContactAwareSafetyFilter):
    """Grip-only reaction (OpenVLA46, 2026-10-14): when slip is detected while the controller is
    holding the object, command the gripper closed; never change the arm's motion.

    "Slip detected" = the slip-risk tier is elevated or critical -- the same thresholds and
    hysteresis as `update_risk`. The close command is `close_fraction` (the policy's open-fraction
    units: 0.0 = fully closed). A release the policy asks for (open fraction >= `release_fraction`,
    the controller's own open trigger) always passes through. Object-lost and force are still scored
    and logged but do not act. When closing, `info["grip_close_target_m"]` holds the per-finger
    target width, so the caller can apply it after the controller's own grip lock (which never lets
    a command close tighter than the level it locked at the start of the hold).
    """

    def __init__(
        self,
        config: SafetyFilterConfig | None = None,
        close_fraction: float = 0.0,
        release_fraction: float = 0.65,
        gripper_range_m: tuple[float, float] = (0.0, 0.04),
    ):
        super().__init__(config)
        self.close_fraction = float(close_fraction)
        self.release_fraction = float(release_fraction)
        self.gripper_range_m = gripper_range_m

    def filter(self, action: np.ndarray, forecast: dict, controller_mode: str) -> tuple[np.ndarray, dict]:
        risk = self.update_risk(forecast, controller_mode)
        action = np.asarray(action, dtype=np.float64).reshape(ACTION_DIM).copy()
        corrected = action.copy()  # motion (action[:6]) is never touched
        closing = (
            controller_mode in self.config.holding_modes
            and self._slip_tier in ("elevated", "critical")
            and action[6] < self.release_fraction
        )
        if closing:
            corrected[6] = min(action[6], self.close_fraction)
        low, high = self.gripper_range_m
        info = {
            "risk": risk,
            "translation_scale": 1.0,
            "rotation_scale": 1.0,
            "ema_alpha": None,
            "gripper_ratchet_applied": bool(closing and corrected[6] != action[6]),
            "grip_close_requested": bool(closing),
            "grip_close_target_m": (low + self.close_fraction * (high - low)) if closing else None,
            "raw_action": action,
            "corrected_action": corrected,
        }
        return corrected, info


# =============================================================================================
# 3. Calibration ("training") for a rule-based filter
# =============================================================================================
#
# This block has no weights to fit with gradient descent (see the module docstring). What it
# needs is calibration of `SafetyFilterConfig`'s constants, in three tiers of effort:
#
#   Level 0 (already done, free): `SafetyFilterConfig.from_checkpoint(...)` reuses the
#   Contact World Model's OWN validation-tuned slip/object-lost thresholds instead of
#   guessing new ones. Do this first; it is correct by construction and costs nothing.
#
#   Level 1 (recommended next step -- search, not gradients): the remaining constants
#   (slip_enter_critical, the per-tier scales/alphas, force_spike_n, critical_close_nudge)
#   trade safety against conservatism -- too aggressive is slow/jerky even on easy grasps,
#   too permissive never fires. Tune them the same way this project already tunes its other
#   controller constants (CARRY_FILTER_ALPHA, GRIP_LOCK_EXTRA_MARGIN, ...): by running the
#   closed-loop MuJoCo rollout (Cell P) over a fixed batch of seeds/cube starts once per
#   candidate config and scoring the outcomes, instead of hand-tuning by eye. A random
#   search or a black-box optimizer (Optuna, CMA-ES) over ~5-8 continuous constants is more
#   than sufficient -- this is not an RL problem: the objective is cheap to evaluate (sim,
#   not the real robot) and the parameter count is small. `evaluate_filter_config` and
#   `random_search_calibrate` below are the harness; wire `rollout_fn` to a thin wrapper
#   around Cell P's rollout loop that builds `ContactAwareSafetyFilter(config)` fresh per
#   rollout and returns one outcome dict per call.
#
#   Level 2 (only if Level 1 isn't enough -- future work, not needed today): replace
#   individual rules with a learned safety critic Q_risk(risk_features, action), trained by
#   TD/Monte-Carlo regression against the same slip/object-lost labels already computed in
#   `contact_world_model.data.derive_targets` (reward = -1 on a slip/lost event within the
#   next H steps), then used to veto or rescale candidate actions whose predicted risk
#   exceeds a bound -- e.g. Thananjeyan, Balakrishna, Rosolia, Li, McAllister, Levine,
#   Borrelli & Goldberg, "Recovery RL: Safe Reinforcement Learning with Learned Recovery
#   Zones" (RA-L, 2021). This is listed for completeness, not because today's filter needs
#   it: the Contact World Model it already leans on scores slip F1=0.95 / object-lost
#   F1=0.92 on the sealed T4 test split, so a hand-designed rule on top of that signal has
#   little headroom left for a second learned model to add.


def evaluate_filter_config(config: SafetyFilterConfig, rollout_fn, seeds: list) -> dict:
    """Runs `rollout_fn(config, seed)` for every seed and aggregates outcomes.

    `rollout_fn` is supplied by the caller (e.g. a thin wrapper around Cell P's rollout
    loop that builds a fresh `ContactAwareSafetyFilter(config)`, runs one rollout for
    `seed`, and returns early instead of saving a dataset demo) and must return a dict with
    at least: {"success": bool, "dropped": bool, "mean_speed_mm_s": float,
    "safety_hold_frac": float} (fraction of ticks spent at risk tier "critical").
    """
    outcomes = [rollout_fn(config, seed) for seed in seeds]
    n = max(1, len(outcomes))
    return {
        "n_rollouts": len(outcomes),
        "success_rate": sum(o["success"] for o in outcomes) / n,
        "drop_rate": sum(o["dropped"] for o in outcomes) / n,
        "mean_speed_mm_s": float(np.mean([o["mean_speed_mm_s"] for o in outcomes])) if outcomes else 0.0,
        "mean_safety_hold_frac": float(np.mean([o["safety_hold_frac"] for o in outcomes])) if outcomes else 0.0,
    }


def random_search_calibrate(
    base_config: SafetyFilterConfig,
    rollout_fn,
    seeds: list,
    n_trials: int = 30,
    rng: np.random.Generator | None = None,
    search_space: dict[str, tuple[float, float]] | None = None,
) -> tuple[SafetyFilterConfig, list[dict]]:
    """Random search over a handful of `SafetyFilterConfig` fields (default ranges below).
    Scores each trial as success_rate - drop_rate, minus a small penalty for being
    needlessly slow or needlessly cautious, so the search cannot "win" by freezing the arm
    for the whole episode. Returns the best config and the full trial log, so a person can
    inspect the safety/speed trade-off instead of trusting one scalar score."""
    rng = rng or np.random.default_rng(0)
    search_space = search_space or {
        "slip_enter_critical": (base_config.slip_enter_elevated + 0.05, 0.95),
        "elevated_translation_scale": (0.15, 0.70),
        "critical_ema_alpha": (0.05, 0.40),
        "critical_close_nudge": (0.0, 0.08),
        "force_spike_n": (2.5, 6.0),
    }
    trials: list[dict] = []
    best_config, best_score = base_config, -np.inf
    for _ in range(n_trials):
        trial_config = replace(base_config)
        for field_name, (low, high) in search_space.items():
            setattr(trial_config, field_name, float(rng.uniform(low, high)))
        metrics = evaluate_filter_config(trial_config, rollout_fn, seeds)
        score = metrics["success_rate"] - metrics["drop_rate"] - 0.1 * metrics["mean_safety_hold_frac"]
        trials.append({"config": trial_config, "metrics": metrics, "score": score})
        if score > best_score:
            best_config, best_score = trial_config, score
    return best_config, trials
