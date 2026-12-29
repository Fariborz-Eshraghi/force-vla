"""Tests for the simple slip CNN as the safety filter's perception (`slip_cnn.py`).

The first group needs no data. The rest use the trained run (`slip_cnn_runs/simple_v2`) and a
cached T3 test demo, and are skipped when those are not on disk.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))  # find the project folder
from paths import DATA_DIR  # noqa: E402

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from contact_world_model.safety_filter import ContactAwareSafetyFilter, SafetyFilterConfig, SlipGripFilter
from contact_world_model.slip_cnn import (
    DEFAULT_RUN_DIR,
    HISTORY_FRAMES,
    SlipCNN,
    SlipCNNForecaster,
    frame_channels,
    load_slip_cnn,
    slip_cnn_filter_config,
    slip_logits,
)

DEMO_DIR = DATA_DIR / "T3" / "baseline" / "demo_457"  # a SlipCNN01 test demo
needs_run = pytest.mark.skipif(not (DEFAULT_RUN_DIR / "best.pt").is_file(), reason="trained run not on disk")
needs_demo = pytest.mark.skipif(not (DEMO_DIR / "worldmodel_cache.npz").is_file(), reason="demo cache not on disk")


def cnn_forecast(slip_prob=0.0, lost_prob=0.0, force=1.8):
    return {"slip_prob": slip_prob, "lost_prob": lost_prob, "right_force_n": force, "left_force_n": force,
            "low_confidence": False}


def test_measured_lost_counts_only_while_holding():
    f = ContactAwareSafetyFilter(SafetyFilterConfig(lost_enter=0.5, lost_exit=0.5, lost_requires_holding=True))
    action = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3])
    for mode in ("open", "closing", "approach"):  # nothing touched yet: not "lost"
        out, info = f.filter(action, cnn_forecast(lost_prob=1.0), mode)
        assert not info["risk"].object_lost
        assert not np.allclose(out[:3], 0.0)  # motion passes through, not frozen
    out, info = f.filter(action, cnn_forecast(lost_prob=1.0), "carrying")
    assert info["risk"].object_lost and info["risk"].tier == "critical"
    assert np.allclose(out[:6], 0.0)
    # The baseline path scores risk through update_risk with the same mode argument.
    assert not f.update_risk(cnn_forecast(lost_prob=1.0), "open").object_lost
    assert f.update_risk(cnn_forecast(lost_prob=1.0), "carrying").object_lost


def test_world_model_default_lost_behavior_unchanged():
    f = ContactAwareSafetyFilter(SafetyFilterConfig())
    assert f.update_risk(cnn_forecast(lost_prob=0.9)).object_lost            # legacy one-argument call
    assert f.update_risk(cnn_forecast(lost_prob=0.9), "open").object_lost    # mode ignored by default


@needs_run
def test_filter_config_from_cnn_threshold():
    cfg = slip_cnn_filter_config()
    t = cfg.slip_enter_elevated
    assert 0.0 < t < 1.0
    assert cfg.slip_exit == pytest.approx(max(0.05, t - 0.20))
    assert cfg.slip_enter_critical == pytest.approx(min(0.95, t + 0.40))
    assert cfg.lost_requires_holding and cfg.lost_enter == cfg.lost_exit == 0.5
    with pytest.raises(AttributeError):
        slip_cnn_filter_config(not_a_field=1)


@needs_run
def test_forecaster_contact_force_and_warmup():
    fc = SlipCNNForecaster(device="cpu")
    blank = np.zeros((320, 240, 3), np.uint8)
    assert fc.forecast() is None
    for i in range(HISTORY_FRAMES + 2):
        fc.push_frame(blank, blank, blank, blank, 0.02, right_contact=False, left_contact=False,
                      right_force_n=0.0, left_force_n=0.5)
        out = fc.forecast()
        assert out["low_confidence"] == (i + 1 < HISTORY_FRAMES)
        assert out["lost_prob"] == (1.0 if i + 1 >= 3 else 0.0)
        assert out["right_force_n"] == 0.0 and out["left_force_n"] == 0.5
        assert 0.0 <= out["slip_prob"] <= 1.0
    fc.push_frame(blank, blank, blank, blank, 0.02, right_contact=True, left_contact=False)
    assert fc.forecast()["lost_prob"] == 0.0 and fc.forecast()["no_contact_frames"] == 0
    fc.reset()
    assert fc.forecast() is None


@needs_run
def test_weights_load_strictly_into_the_4_layer_cnn():
    model = SlipCNN()
    state = torch.load(DEFAULT_RUN_DIR / "best.pt", map_location="cpu")
    model.load_state_dict(state)  # strict: any architecture mismatch raises
    assert sum(p.numel() for p in model.parameters()) == 252_321
    convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    assert len(convs) == 4 and [c.out_channels for c in convs] == [32, 64, 128, 128]
    assert all(isinstance(m, torch.nn.GroupNorm) for m in model.modules() if "Norm" in type(m).__name__)


@needs_run
@needs_demo
def test_streaming_equals_batch_on_cached_frames():
    with np.load(DEMO_DIR / "worldmodel_cache.npz") as cache:
        frames = np.stack([frame_channels(cache["right_rgb"][i], cache["left_rgb"][i], cache["right_marker_flow"][i],
                                          cache["left_marker_flow"][i]) for i in range(len(cache["slip_binary"]))])
    fc = SlipCNNForecaster(device="cpu")
    streamed = []
    for frame_index in range(len(frames)):
        fc._frames.append(frames[frame_index])          # bypass resizing: these are already 96x96
        fc._frames = fc._frames[-HISTORY_FRAMES:]
        fc._frames_seen += 1
        streamed.append(fc.slip_logit())
    t = np.arange(len(frames))
    history = np.maximum(t[:, None] - np.arange(HISTORY_FRAMES - 1, -1, -1), 0)
    batch = slip_logits(fc.model, torch.from_numpy(frames[history].reshape(len(frames), -1, 96, 96))).numpy()
    assert np.allclose(streamed, batch, atol=1e-4)


@needs_run
@needs_demo
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_answer_does_not_depend_on_batch_size():
    model, _ = load_slip_cnn(device="cuda")
    with np.load(DEMO_DIR / "worldmodel_cache.npz") as cache:
        frames = np.stack([frame_channels(cache["right_rgb"][i], cache["left_rgb"][i], cache["right_marker_flow"][i],
                                          cache["left_marker_flow"][i]) for i in range(60)])
    t = np.arange(len(frames))
    x = torch.from_numpy(frames[np.maximum(t[:, None] - np.arange(HISTORY_FRAMES - 1, -1, -1), 0)].reshape(len(t), -1, 96, 96)).cuda()
    batch = slip_logits(model, x).cpu().numpy()
    single = np.array([float(slip_logits(model, x[i:i + 1])[0]) for i in range(len(t))])
    assert np.abs(batch - single).max() < 1e-4


@needs_demo
def test_live_input_path_rebuilds_the_training_cache_exactly():
    """Full-resolution frames decoded from the demo's videos -> frame_channels() must equal the
    96x96 arrays the CNN was trained on (same decoder, same INTER_AREA resize)."""
    with np.load(DEMO_DIR / "worldmodel_cache.npz") as cache:
        trim = int(cache["trim_start_offset"])
        cached = {k: cache[k] for k in ("right_rgb", "left_rgb", "right_marker_flow", "left_marker_flow")}
    captures = {k: cv2.VideoCapture(str(DEMO_DIR / side / f"fots_{kind}.mp4")) for k, side, kind in (
        ("right_rgb", "right", "tactile_rgb"), ("left_rgb", "left", "tactile_rgb"),
        ("right_marker_flow", "right", "marker_flow"), ("left_marker_flow", "left", "marker_flow"))}
    for capture in captures.values():
        capture.set(cv2.CAP_PROP_POS_FRAMES, trim)
    for i in range(min(40, len(cached["right_rgb"]))):
        decoded = {}
        for key, capture in captures.items():
            ok, bgr = capture.read()
            assert ok
            decoded[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        live = frame_channels(decoded["right_rgb"], decoded["left_rgb"], decoded["right_marker_flow"], decoded["left_marker_flow"])
        expected = frame_channels(cached["right_rgb"][i], cached["left_rgb"][i], cached["right_marker_flow"][i], cached["left_marker_flow"][i])
        assert np.array_equal(live, expected), f"frame {i}"


def test_slip_grip_filter_never_changes_motion_and_closes_only_on_slip_while_holding():
    cfg = SafetyFilterConfig(slip_enter_elevated=0.45, slip_enter_critical=0.85, slip_exit=0.25,
                             lost_enter=0.5, lost_exit=0.5, lost_requires_holding=True)
    f = SlipGripFilter(cfg)
    action = np.array([0.012, -0.004, 0.02, 0.01, -0.02, 0.005, 0.30])
    # no slip -> everything passes through
    out, info = f.filter(action, cnn_forecast(slip_prob=0.05), "carrying")
    assert np.array_equal(out, action) and not info["grip_close_requested"] and info["grip_close_target_m"] is None
    # slip while holding -> gripper closes, motion untouched
    for prob in (0.6, 0.97):
        out, info = f.filter(action, cnn_forecast(slip_prob=prob), "carrying")
        assert np.array_equal(out[:6], action[:6]) and out[6] == 0.0
        assert info["grip_close_requested"] and info["grip_close_target_m"] == 0.0
        assert info["translation_scale"] == info["rotation_scale"] == 1.0
    # still slipping (hysteresis: stays detected until below slip_exit) but the policy asks to release -> release passes
    out, info = f.filter(np.r_[action[:6], 0.9], cnn_forecast(slip_prob=0.9), "carrying")
    assert out[6] == 0.9 and not info["grip_close_requested"]
    # object lost -> no freeze, motion untouched
    out, info = f.filter(action, cnn_forecast(slip_prob=0.0, lost_prob=1.0), "carrying")
    assert info["risk"].object_lost and np.array_equal(out[:6], action[:6])
    # slip outside holding modes (approach, closing) -> no action
    g = SlipGripFilter(cfg)
    for mode in ("open", "closing"):
        out, info = g.filter(action, cnn_forecast(slip_prob=0.99), mode)
        assert np.array_equal(out, action) and not info["grip_close_requested"]
