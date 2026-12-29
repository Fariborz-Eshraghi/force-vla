"""Unit tests for `ContactAwareSafetyFilter.filter()`'s velocity-space correction.

These construct `ContactAwareSafetyFilter` / `SafetyFilterConfig` directly and feed
hand-built forecast dicts -- no `ContactForecaster`, no Contact World Model checkpoint, no
MuJoCo/GPU needed, matching `filter()`'s own actual dependency surface.
"""
import numpy as np
import pytest

from contact_world_model.safety_filter import ContactAwareSafetyFilter, SafetyFilterConfig
from contact_world_model.velocity_space import delta_from_velocity, velocity_from_delta

ACTION_DIM = 7


def make_forecast(slip_prob=0.0, lost_prob=0.0, right_force_n=1.8, left_force_n=1.8,
                   low_confidence=False):
    return {
        "slip_prob": slip_prob, "lost_prob": lost_prob,
        "right_force_n": right_force_n, "left_force_n": left_force_n,
        "low_confidence": low_confidence,
    }


def make_action(dx=0.02, dy=-0.01, dz=0.015, rx=0.05, ry=-0.03, rz=0.02, gripper=0.1):
    return np.array([dx, dy, dz, rx, ry, rz, gripper], dtype=np.float64)


def test_nominal_tier_converges_to_reference_velocity():
    f = ContactAwareSafetyFilter(SafetyFilterConfig())
    action = make_action()
    forecast = make_forecast(slip_prob=0.0, lost_prob=0.0)
    corrected, info = None, None
    for _ in range(100):  # nominal_ema_alpha=0.70 -> (1-0.7)^100 is far below fp precision
        corrected, info = f.filter(action, forecast, "carrying")
    np.testing.assert_allclose(corrected[:6], action[:6], atol=1e-7)
    np.testing.assert_allclose(info["corrected_velocity"], info["reference_velocity"], atol=1e-6)


def test_elevated_and_critical_magnitude_only_cold_start():
    cfg = SafetyFilterConfig()
    action = make_action()
    dt = cfg.control_horizon_s

    for tier_name, slip_prob, scale_t, scale_r, alpha in (
        ("elevated", 0.60, cfg.elevated_translation_scale, cfg.elevated_rotation_scale, cfg.elevated_ema_alpha),
        ("critical", 0.95, cfg.critical_translation_scale, cfg.critical_rotation_scale, cfg.critical_ema_alpha),
    ):
        f = ContactAwareSafetyFilter(cfg)  # fresh instance -> cold start (smoothed state = 0)
        corrected, info = f.filter(action, make_forecast(slip_prob=slip_prob), "carrying")
        assert info["risk"].tier == tier_name

        expected_translation = alpha * scale_t * action[:3]
        expected_rotation = alpha * scale_r * action[3:6]
        np.testing.assert_allclose(corrected[:3], expected_translation, atol=1e-9)
        np.testing.assert_allclose(corrected[3:6], expected_rotation, atol=1e-9)

        # direction preserved (current tier scales are all positive -- see the dedicated
        # negative-scale test below for the one case where this would NOT hold)
        raw_dir = action[:3] / np.linalg.norm(action[:3])
        corrected_dir = corrected[:3] / np.linalg.norm(corrected[:3])
        np.testing.assert_allclose(corrected_dir, raw_dir, atol=1e-9)


def test_object_lost_zero_velocity_and_delta():
    f = ContactAwareSafetyFilter(SafetyFilterConfig())
    action = make_action()
    # Build up nonzero smoothed state first (nominal tier), to prove the override is
    # unconditional, not just "zero because nothing had accumulated yet".
    for _ in range(10):
        f.filter(action, make_forecast(slip_prob=0.0, lost_prob=0.0), "carrying")

    corrected, info = f.filter(action, make_forecast(lost_prob=0.9), "carrying")
    assert info["risk"].object_lost is True
    np.testing.assert_allclose(corrected[:6], np.zeros(6), atol=1e-12)
    np.testing.assert_allclose(info["corrected_velocity"], np.zeros(6), atol=1e-12)


class _LegacyDeltaFilter:
    """Verbatim reimplementation of the PRE-REFACTOR `filter()` body (delta-space scale +
    EMA + gripper ratchet/nudge), used only by `test_regression_matches_legacy_delta_formula`
    to prove the velocity-space refactor produces numerically identical output. Reuses a real
    `ContactAwareSafetyFilter` instance's `update_risk` (that method was NOT changed by the
    refactor) so both sides make identical tier/risk decisions; everything below that point
    (scaling, smoothing, gripper) is hand-duplicated from the old formula, not imported."""

    def __init__(self, config: SafetyFilterConfig):
        self._risk_source = ContactAwareSafetyFilter(config)
        self.config = config
        self._smoothed_translation = np.zeros(3, dtype=np.float64)
        self._smoothed_rotation = np.zeros(3, dtype=np.float64)
        self._last_gripper_applied = None
        self._last_mode = None

    def filter(self, action, forecast, controller_mode):
        cfg = self.config
        if controller_mode != self._last_mode:
            self._smoothed_translation[:] = 0.0
            self._smoothed_rotation[:] = 0.0
            self._last_gripper_applied = None
            self._last_mode = controller_mode

        risk = self._risk_source.update_risk(forecast)
        action = np.asarray(action, dtype=np.float64).reshape(ACTION_DIM).copy()
        translation, rotation, gripper = action[:3], action[3:6], action[6]
        in_holding_mode = controller_mode in cfg.holding_modes

        if risk.object_lost:
            translation_scale, rotation_scale, alpha = 0.0, 0.0, cfg.object_lost_ema_alpha
        elif not in_holding_mode:
            translation_scale, rotation_scale, alpha = (
                cfg.nominal_translation_scale, cfg.nominal_rotation_scale, cfg.nominal_ema_alpha
            )
        elif risk.tier == "critical":
            translation_scale, rotation_scale, alpha = (
                cfg.critical_translation_scale, cfg.critical_rotation_scale, cfg.critical_ema_alpha
            )
        elif risk.tier == "elevated":
            translation_scale, rotation_scale, alpha = (
                cfg.elevated_translation_scale, cfg.elevated_rotation_scale, cfg.elevated_ema_alpha
            )
        else:
            translation_scale, rotation_scale, alpha = (
                cfg.nominal_translation_scale, cfg.nominal_rotation_scale, cfg.nominal_ema_alpha
            )

        scaled_translation = translation * translation_scale
        scaled_rotation = rotation * rotation_scale
        self._smoothed_translation = alpha * scaled_translation + (1 - alpha) * self._smoothed_translation
        self._smoothed_rotation = alpha * scaled_rotation + (1 - alpha) * self._smoothed_rotation

        gripper_out = float(gripper)
        if in_holding_mode and risk.tier in ("elevated", "critical") and not risk.object_lost:
            if self._last_gripper_applied is not None:
                gripper_out = min(gripper_out, self._last_gripper_applied)
            if risk.tier == "critical" and not risk.force_spike:
                gripper_out = max(0.0, gripper_out - cfg.critical_close_nudge)
        self._last_gripper_applied = gripper_out if in_holding_mode else None

        return np.concatenate([self._smoothed_translation, self._smoothed_rotation, [gripper_out]])


def test_regression_matches_legacy_delta_formula():
    cfg = SafetyFilterConfig()
    new_filter = ContactAwareSafetyFilter(cfg)
    legacy_filter = _LegacyDeltaFilter(cfg)

    rng = np.random.default_rng(42)
    scenarios = [
        # (mode, slip_prob, lost_prob) spanning every tier/mode branch `filter()` can take
        ("open", 0.0, 0.0),                 # non-holding mode -> pass-through
        ("carrying", 0.0, 0.0),             # nominal
        ("carrying", 0.60, 0.0),            # elevated
        ("carrying", 0.95, 0.0),            # critical
        ("closed_hold", 0.95, 0.0),         # critical, different holding mode
        ("carrying", 0.95, 0.0),            # critical again (mode unchanged, state carries)
        ("carrying", 0.0, 0.9),             # object_lost
        ("carrying", 0.0, 0.0),             # back to nominal after loss
    ]
    for mode, slip_prob, lost_prob in scenarios:
        action = rng.normal(scale=0.02, size=7)
        action[6] = rng.uniform(0.0, 1.0)
        forecast = make_forecast(slip_prob=slip_prob, lost_prob=lost_prob)

        new_corrected, _ = new_filter.filter(action.copy(), forecast, mode)
        legacy_corrected = legacy_filter.filter(action.copy(), forecast, mode)

        np.testing.assert_allclose(new_corrected, legacy_corrected, rtol=1e-9, atol=1e-9)


def test_gripper_ratchet_and_critical_nudge_unchanged():
    cfg = SafetyFilterConfig()
    f = ContactAwareSafetyFilter(cfg)
    action = make_action(gripper=0.5)

    # Establish a holding grip value first (nominal tier) so the ratchet has a baseline.
    _, info0 = f.filter(action, make_forecast(slip_prob=0.0), "carrying")
    gripper_after_nominal = info0["corrected_action"][6]

    # Critical tier: gripper should only ever go down (ratchet) and get nudged tighter.
    prev_gripper = gripper_after_nominal
    for _ in range(5):
        _, info = f.filter(action, make_forecast(slip_prob=0.95), "carrying")
        g = info["corrected_action"][6]
        assert g <= prev_gripper + 1e-12
        prev_gripper = g
    assert prev_gripper < gripper_after_nominal  # the nudge actually moved it

    # A force spike should suppress the nudge but the ratchet (never re-open) still holds.
    _, info_spike = f.filter(action, make_forecast(slip_prob=0.95, right_force_n=10.0), "carrying")
    assert info_spike["risk"].force_spike is True
    assert info_spike["corrected_action"][6] <= prev_gripper + 1e-12


def test_velocity_delta_helpers_used_by_filter():
    cfg = SafetyFilterConfig()
    f = ContactAwareSafetyFilter(cfg)
    action = make_action()
    _, info = f.filter(action, make_forecast(slip_prob=0.0), "carrying")
    expected_v_ref = velocity_from_delta(action[:3], cfg.control_horizon_s)
    expected_w_ref = velocity_from_delta(action[3:6], cfg.control_horizon_s)
    np.testing.assert_allclose(info["reference_velocity"][:3], expected_v_ref, atol=1e-12)
    np.testing.assert_allclose(info["reference_velocity"][3:], expected_w_ref, atol=1e-12)
    # and the inverse direction is consistent with what filter() returned as a delta
    np.testing.assert_allclose(
        delta_from_velocity(info["corrected_velocity"][:3], cfg.control_horizon_s),
        info["corrected_action"][:3], atol=1e-12,
    )


def test_filter_chunk_raw_scale_path_unchanged():
    cfg = SafetyFilterConfig()
    f = ContactAwareSafetyFilter(cfg)
    chunk = np.stack([make_action(), make_action(dx=0.03, dy=0.01, dz=-0.02, gripper=0.2)])
    forecast = make_forecast(slip_prob=0.60)

    corrected, info = f.filter_chunk(chunk, forecast, "carrying")

    f2 = ContactAwareSafetyFilter(cfg)
    direct_corrected0, _ = f2.filter(chunk[0], forecast, "carrying")
    np.testing.assert_allclose(corrected[0], direct_corrected0, atol=1e-12)

    scale = np.array([info["translation_scale"]] * 3 + [info["rotation_scale"]] * 3 + [1.0])
    np.testing.assert_allclose(corrected[1], chunk[1] * scale, atol=1e-12)


def test_info_dict_backward_compatible_keys():
    f = ContactAwareSafetyFilter(SafetyFilterConfig())
    _, info = f.filter(make_action(), make_forecast(), "carrying")
    for key in (
        "risk", "translation_scale", "rotation_scale", "ema_alpha",
        "gripper_ratchet_applied", "raw_action", "corrected_action",
        "reference_velocity", "corrected_velocity", "velocity_residual",
    ):
        assert key in info


def test_mode_change_resets_velocity_state():
    cfg = SafetyFilterConfig()
    f = ContactAwareSafetyFilter(cfg)
    action = make_action()
    for _ in range(20):  # build up steady-state nonzero smoothed velocity in "carrying"
        f.filter(action, make_forecast(slip_prob=0.60), "carrying")

    # Switch to a different holding mode -> must behave as a cold start, not carry over.
    corrected, _ = f.filter(action, make_forecast(slip_prob=0.60), "closed_hold")
    expected = cfg.elevated_ema_alpha * cfg.elevated_translation_scale * action[:3]
    np.testing.assert_allclose(corrected[:3], expected, atol=1e-9)


def test_velocity_residual_is_magnitude_only():
    f = ContactAwareSafetyFilter(SafetyFilterConfig())
    _, info = f.filter(make_action(), make_forecast(slip_prob=0.60), "carrying")
    residual = info["velocity_residual"]
    assert residual.d_theta_v == 0.0
    assert residual.d_phi_v == 0.0
    assert residual.d_theta_w == 0.0
    assert residual.d_phi_w == 0.0


def test_negative_scale_known_divergence_documented():
    """Documents a deliberate, currently-inert divergence from the old behavior: the old
    delta-space formula (`translation * scale`) flips direction for a negative scale, while
    the velocity-space residual clamps magnitude to >= 0 (`spherical_to_cartesian`'s own
    contract), losing the flip. No calibrated tier scale is ever negative (all are in [0, 1]
    across the full v1-v6 calibration history), so this never fires in practice -- this test
    exists only so a future change to the scale ranges can't silently reintroduce it."""
    cfg = SafetyFilterConfig(elevated_translation_scale=-0.5, elevated_rotation_scale=1.0)
    f = ContactAwareSafetyFilter(cfg)
    action = make_action()
    corrected, _ = f.filter(action, make_forecast(slip_prob=0.60), "carrying")

    legacy = _LegacyDeltaFilter(cfg)
    legacy_corrected = legacy.filter(action.copy(), make_forecast(slip_prob=0.60), "carrying")

    # Translation (negative scale) diverges: legacy flips sign, new filter clamps to zero.
    assert not np.allclose(corrected[:3], legacy_corrected[:3])
    np.testing.assert_allclose(corrected[:3], np.zeros(3), atol=1e-9)
    # Rotation (positive scale) is unaffected and still matches exactly.
    np.testing.assert_allclose(corrected[3:6], legacy_corrected[3:6], atol=1e-9)
