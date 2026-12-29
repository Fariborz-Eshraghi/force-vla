"""Leakage-free, episode-level evaluation for a dedicated slip-heavy test set.

The benchmark is intentionally separate from ``T3/baseline``.  It consumes the same files as
the training preprocessor, but it never creates or modifies the training manifest and never
fits a threshold on benchmark labels.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .data import CACHE_FILENAME, derive_targets
from .evaluation import eval_context_frames
from .preprocessing import build_episode_cache, discover_episodes
from .training import load_trained_model

BENCHMARK_SLIP_TRANSLATION_MM = 2.0
BENCHMARK_SLIP_ROTATION_DEG = 2.0


def derive_benchmark_targets(data: dict) -> dict[str, np.ndarray]:
    """Derive the current 2 mm / 2 deg task without rewriting a test dataset's caches."""
    targets = derive_targets(data)
    motion = (
        np.asarray(data["translation_delta_mm"]) > BENCHMARK_SLIP_TRANSLATION_MM
    ) | (
        np.asarray(data["rotation_delta_deg"]) > BENCHMARK_SLIP_ROTATION_DEG
    )
    targets["slip"] = np.asarray(targets["pose_mask"] & motion, dtype=bool)
    return targets


def benchmark_episode_dirs(dataset_dir: Path) -> list[Path]:
    """Return only live OpenVLA ``demo_*`` episodes, in numeric order."""
    real, _ = discover_episodes(Path(dataset_dir))
    return sorted(real, key=lambda path: int(path.name.removeprefix("demo_")))


def build_benchmark_caches(dataset_dir: Path, overwrite: bool = False) -> list[dict]:
    """Build 96x96 model-input caches without creating a train/val/test manifest."""
    metadata = []
    episodes = benchmark_episode_dirs(dataset_dir)
    for index, episode_dir in enumerate(episodes, start=1):
        item = build_episode_cache(episode_dir, overwrite=overwrite)
        if item is None:
            raise RuntimeError(f"Missing slip ground truth: {episode_dir}")
        metadata.append(item)
        if index % 20 == 0 or index == len(episodes):
            print(f"benchmark caches: {index}/{len(episodes)}", flush=True)
    return metadata


def _run_starts(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return np.flatnonzero(mask & ~np.r_[False, mask[:-1]])


def _run_ends(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return np.flatnonzero(mask & ~np.r_[mask[1:], False])


def _average_precision(probability: np.ndarray, target: np.ndarray) -> float | None:
    """Average precision with tied scores handled as one threshold group."""
    probability = np.asarray(probability, dtype=np.float64)
    target = np.asarray(target, dtype=bool)
    positives = int(target.sum())
    if positives == 0:
        return None
    order = np.argsort(-probability, kind="mergesort")
    scores = probability[order]
    labels = target[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(~labels)
    group_ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    recall = tp[group_ends] / positives
    precision = tp[group_ends] / np.maximum(tp[group_ends] + fp[group_ends], 1)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total == 0:
        return None
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def _to_image_tensor(array: np.ndarray, device: str) -> torch.Tensor:
    contiguous = np.ascontiguousarray(array)
    return torch.from_numpy(contiguous).permute(0, 3, 1, 2).unsqueeze(0).to(device)


@torch.inference_mode()
def predict_episode(
    model: torch.nn.Module,
    cache_path: Path,
    window_len: int,
    device: str = "cuda",
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    """Causal chunked inference with every post-context frame scored exactly once."""
    with np.load(cache_path) as archive:
        data = {key: archive[key] for key in archive.files}
    targets = derive_benchmark_targets(data)
    n_frames = len(data["sim_time_s"])
    context = eval_context_frames(window_len)
    slip_probability = np.full(n_frames, np.nan, dtype=np.float32)
    background_right = _to_image_tensor(data["right_rgb"][:1], device)[:, 0]
    background_left = _to_image_tensor(data["left_rgb"][:1], device)[:, 0]
    amp_enabled = bool(use_amp and str(device).startswith("cuda"))

    score_cursor = context
    while score_cursor < n_frames:
        window_start = max(0, score_cursor - context)
        window_end = min(n_frames, window_start + window_len)
        local_score_start = score_cursor - window_start
        selection = slice(window_start, window_end)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            output = model(
                _to_image_tensor(data["right_rgb"][selection], device),
                _to_image_tensor(data["left_rgb"][selection], device),
                torch.from_numpy(np.ascontiguousarray(data["gripper_opening_m"][selection]))
                .float().unsqueeze(0).to(device),
                background_right,
                background_left,
                _to_image_tensor(data["right_marker_flow"][selection], device),
                _to_image_tensor(data["left_marker_flow"][selection], device),
            )
        probabilities = torch.sigmoid(output["slip_logit"].float())[0].cpu().numpy()
        slip_probability[score_cursor:window_end] = probabilities[local_score_start:]
        if window_end <= score_cursor:
            raise RuntimeError("Causal benchmark window did not advance")
        score_cursor = window_end

    return {
        "sim_time_s": np.asarray(data["sim_time_s"], dtype=np.float64),
        "slip_probability": slip_probability,
        "slip_target": np.asarray(targets["slip"], dtype=bool),
        "stable_holding": np.asarray(targets["pose_mask"] & ~targets["slip"], dtype=bool),
        "object_lost": np.asarray(targets["object_lost"], dtype=bool),
        "pose_mask": np.asarray(targets["pose_mask"], dtype=bool),
    }


def summarize_episode_predictions(
    episodes: Iterable[dict[str, np.ndarray]],
    threshold: float,
    detection_window_s: float = 0.100,
) -> dict:
    """Rare-event metrics aggregated without joining event runs across episode boundaries."""
    episodes = list(episodes)
    event_count = 0
    caught_count = 0
    delays_ms: list[float] = []
    false_alarm_count = 0
    stable_seconds = 0.0
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for episode in episodes:
        times = episode["sim_time_s"]
        probability = episode["slip_probability"]
        target = episode["slip_target"]
        valid = np.isfinite(probability)
        eligible = valid & episode["pose_mask"]
        probabilities.append(probability[eligible])
        targets.append(target[eligible])
        prediction = valid & (probability >= threshold)

        for onset in _run_starts(target):
            if not valid[onset]:
                continue
            event_count += 1
            deadline = times[onset] + detection_window_s + 1e-9
            candidates = np.flatnonzero(
                prediction & (np.arange(len(times)) >= onset) & (times <= deadline)
            )
            if len(candidates):
                caught_count += 1
                delays_ms.append(float(max(0.0, times[candidates[0]] - times[onset]) * 1000.0))

        stable = valid & episode["stable_holding"]
        if len(times) > 1:
            frame_period = float(np.median(np.diff(times)))
        else:
            frame_period = 1.0 / 30.0
        stable_seconds += float(stable.sum()) * frame_period
        previous_prediction = np.r_[False, prediction[:-1]]
        false_alarm_count += int((prediction & stable & ~previous_prediction).sum())

    probability_all = np.concatenate(probabilities) if probabilities else np.empty(0)
    target_all = np.concatenate(targets) if targets else np.empty(0, dtype=bool)
    recall = caught_count / event_count if event_count else None
    delay_array = np.asarray(delays_ms, dtype=np.float64)
    return {
        "threshold": float(threshold),
        "threshold_policy": "chosen on baseline validation; never fit on this benchmark",
        "label_rule": {
            "translation_threshold_mm": BENCHMARK_SLIP_TRANSLATION_MM,
            "rotation_threshold_deg": BENCHMARK_SLIP_ROTATION_DEG,
            "contact_required": True,
        },
        "detection_window_ms": float(detection_window_s * 1000.0),
        "event_count": int(event_count),
        "events_caught": int(caught_count),
        "event_recall": recall,
        "event_recall_wilson_95": _wilson_interval(caught_count, event_count),
        "detection_delay_ms_median": float(np.median(delay_array)) if len(delay_array) else None,
        "detection_delay_ms_p90": float(np.percentile(delay_array, 90)) if len(delay_array) else None,
        "false_alarm_events": int(false_alarm_count),
        "stable_holding_minutes": float(stable_seconds / 60.0),
        "false_alarms_per_stable_minute": float(false_alarm_count / max(stable_seconds / 60.0, 1e-12)),
        "pr_auc_average_precision": _average_precision(probability_all, target_all),
        "frames_scored_in_hand": int(len(target_all)),
        "positive_frames_scored": int(target_all.sum()),
    }


def audit_slip_heavy_set(dataset_dir: Path, drop_link_window_s: float = 0.300) -> dict:
    """Check that smoke-test pushes yielded in-contact slip, rather than only drops."""
    reports = []
    total_events = 0
    non_drop_events = 0
    for episode_dir in benchmark_episode_dirs(dataset_dir):
        cache_path = episode_dir / CACHE_FILENAME
        if not cache_path.is_file():
            build_episode_cache(episode_dir)
        with np.load(cache_path) as archive:
            data = {key: archive[key] for key in archive.files}
        targets = derive_benchmark_targets(data)
        times = np.asarray(data["sim_time_s"], dtype=np.float64)
        slip = targets["slip"]
        lost = targets["object_lost"]
        starts = _run_starts(slip)
        episode_non_drop = 0
        for onset in starts:
            linked = bool(np.any(lost & (times >= times[onset]) & (times <= times[onset] + drop_link_window_s)))
            episode_non_drop += int(not linked)
        total_events += len(starts)
        non_drop_events += episode_non_drop
        log = json.loads((episode_dir / "closed_loop_log.json").read_text())
        intervention = log.get("slip_heavy_intervention", {})
        reports.append(
            {
                "demo": episode_dir.name,
                "events": int(len(starts)),
                "non_drop_linked_events": int(episode_non_drop),
                "push_triggered": bool(intervention.get("triggered", log.get("perturbation_applied", False))),
            }
        )
    pushed = sum(item["push_triggered"] for item in reports)
    episodes_with_slip = sum(item["events"] > 0 for item in reports)
    passed = (
        len(reports) >= 20
        and pushed == len(reports)
        and total_events >= 10
        and non_drop_events >= 5
        and non_drop_events / max(total_events, 1) >= 0.25
    )
    return {
        "passed": bool(passed),
        "gate": {
            "minimum_episodes": 20,
            "all_kept_episodes_must_have_triggered_push": True,
            "minimum_in_contact_slip_events": 10,
            "minimum_non_drop_linked_events": 5,
            "minimum_non_drop_linked_fraction": 0.25,
            "drop_link_window_ms": float(drop_link_window_s * 1000.0),
        },
        "episodes": len(reports),
        "episodes_with_slip": int(episodes_with_slip),
        "pushed_episodes": int(pushed),
        "in_contact_slip_events": int(total_events),
        "non_drop_linked_events": int(non_drop_events),
        "non_drop_linked_fraction": float(non_drop_events / max(total_events, 1)),
        "per_episode": reports,
    }


def evaluate_checkpoints(
    checkpoints: dict[str, Path],
    thresholds: dict[str, float],
    dataset_dir: Path,
    output_path: Path,
    device: str = "cuda",
) -> dict:
    """Evaluate checkpoints sequentially so multiple backbones never share GPU memory."""
    episode_dirs = benchmark_episode_dirs(dataset_dir)
    if not episode_dirs:
        raise ValueError(f"No benchmark demos found under {dataset_dir}")
    report = {
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "episodes": len(episode_dirs),
        "created_unix_s": time.time(),
        "models": {},
    }
    for name, checkpoint in checkpoints.items():
        threshold = float(thresholds[name])
        print(f"evaluating {name}: {checkpoint}", flush=True)
        model, config, _ = load_trained_model(Path(checkpoint), device=device)
        model.eval()
        predictions = []
        started = time.time()
        for index, episode_dir in enumerate(episode_dirs, start=1):
            predictions.append(
                predict_episode(
                    model,
                    episode_dir / CACHE_FILENAME,
                    window_len=config.window_len,
                    device=device,
                    use_amp=config.use_amp,
                )
            )
            if index % 20 == 0 or index == len(episode_dirs):
                print(f"  {name}: {index}/{len(episode_dirs)} episodes", flush=True)
        metrics = summarize_episode_predictions(predictions, threshold)
        metrics["fixed_0.5_operating_point"] = summarize_episode_predictions(predictions, 0.5)
        metrics["checkpoint"] = str(Path(checkpoint).resolve())
        metrics["window_len"] = int(config.window_len)
        metrics["evaluation_seconds"] = float(time.time() - started)
        report["models"][name] = metrics
        del predictions, model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2))
    return report


def select_visualization_episode(dataset_dir: Path) -> Path:
    """Choose the cached rollout with the most in-contact slip events."""
    ranked: list[tuple[int, int, Path]] = []
    for episode_dir in benchmark_episode_dirs(dataset_dir):
        cache_path = episode_dir / CACHE_FILENAME
        if not cache_path.is_file():
            build_episode_cache(episode_dir)
        with np.load(cache_path) as archive:
            data = {key: archive[key] for key in archive.files}
        slip = derive_benchmark_targets(data)["slip"]
        ranked.append((len(_run_starts(slip)), int(slip.sum()), episode_dir))
    if not ranked:
        raise ValueError(f"No completed benchmark demos under {dataset_dir}")
    events, _, selected = max(ranked, key=lambda item: (item[0], item[1]))
    if events == 0:
        raise RuntimeError("No retained rollout contains a labelled in-contact slip event yet")
    return selected


def render_intuitive_slip_video(
    dataset_dir: Path,
    checkpoints: dict[str, Path],
    thresholds: dict[str, float],
    demo: str | None = None,
    output_path: Path | None = None,
    device: str = "cuda",
    episode_predictions: dict[str, dict[str, np.ndarray]] | None = None,
) -> tuple[Path, dict]:
    """Render tactile/world replay with any number of model probabilities and ground truth."""
    import cv2
    import imageio.v2 as imageio

    dataset_dir = Path(dataset_dir)
    episode_dir = dataset_dir / demo if demo else select_visualization_episode(dataset_dir)
    if not episode_dir.is_dir():
        raise FileNotFoundError(episode_dir)
    cache_path = episode_dir / CACHE_FILENAME
    if not cache_path.is_file():
        build_episode_cache(episode_dir)
    with np.load(cache_path) as archive:
        data = {key: archive[key] for key in archive.files}
    targets = derive_benchmark_targets(data)
    times = np.asarray(data["sim_time_s"], dtype=np.float64)

    model_predictions: dict[str, np.ndarray] = {}
    single_episode_metrics = {}
    for name, checkpoint in checkpoints.items():
        if episode_predictions is not None and name in episode_predictions:
            prediction = episode_predictions[name]
        else:
            print(f"replay inference: {name}", flush=True)
            model, config, _ = load_trained_model(Path(checkpoint), device=device)
            prediction = predict_episode(
                model, cache_path, config.window_len, device=device, use_amp=config.use_amp
            )
            del model
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        model_predictions[name] = prediction["slip_probability"]
        single_episode_metrics[name] = summarize_episode_predictions(
            [prediction], float(thresholds[name])
        )

    log = json.loads((episode_dir / "closed_loop_log.json").read_text())
    intervention = log.get("slip_heavy_intervention", {})
    push_start = intervention.get("trigger_time_s")
    push_end = intervention.get("active_until_s")
    trim_start = int(np.asarray(data.get("trim_start_offset", 0)).item())

    right_capture = cv2.VideoCapture(str(episode_dir / "right" / "fots_tactile_rgb.mp4"))
    left_capture = cv2.VideoCapture(str(episode_dir / "left" / "fots_tactile_rgb.mp4"))
    world_path = episode_dir / "grasp_front.mp4"
    world_capture = cv2.VideoCapture(str(world_path))
    for capture, path in ((right_capture, "right tactile"), (left_capture, "left tactile")):
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {path} video for {episode_dir.name}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, trim_start)
    world_fps = float(world_capture.get(cv2.CAP_PROP_FPS)) if world_capture.isOpened() else 10.0
    world_fps = world_fps if world_fps > 0 else 10.0
    last_world_index = -1
    world_rgb = np.zeros((270, 360, 3), dtype=np.uint8)

    output_path = Path(output_path or episode_dir / "intuitive_slip_replay.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        output_path, fps=30, codec="libx264", quality=8, macro_block_size=None
    )

    width, height = 1280, 720
    plot_left, plot_right = 90, 1230
    plot_top, plot_bottom = 500, 650
    plot_seconds = 4.0
    colors = {
        "new_cnn": (30, 190, 255),
        "old_cnn": (255, 150, 30),
        "sparsh": (190, 80, 255),
        # Backward-compatible name used by older reports/replays.
        "cnn": (30, 150, 255),
    }  # RGB

    def read_rgb(capture, fallback_shape=(320, 240, 3)):
        ok, frame = capture.read()
        if not ok:
            return np.zeros(fallback_shape, dtype=np.uint8)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    try:
        for frame_index, current_time in enumerate(times):
            right_rgb = read_rgb(right_capture)
            left_rgb = read_rgb(left_capture)
            desired_world_index = max(0, int(round(current_time * world_fps)))
            if world_capture.isOpened() and desired_world_index != last_world_index:
                world_capture.set(cv2.CAP_PROP_POS_FRAMES, desired_world_index)
                candidate = read_rgb(world_capture, fallback_shape=(270, 360, 3))
                if candidate.any():
                    world_rgb = candidate
                last_world_index = desired_world_index

            canvas = np.full((height, width, 3), 22, dtype=np.uint8)
            panels = (
                (world_rgb, 30, "robot / object (approx. sync)"),
                (right_rgb, 460, "right tactile"),
                (left_rgb, 890, "left tactile"),
            )
            for image, x, label in panels:
                resized = cv2.resize(image, (360, 270), interpolation=cv2.INTER_AREA)
                canvas[65:335, x : x + 360] = resized
                cv2.putText(canvas, label, (x, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (235, 235, 235), 2, cv2.LINE_AA)

            true_slip = bool(targets["slip"][frame_index])
            lost = bool(targets["object_lost"][frame_index])
            stable = bool(targets["pose_mask"][frame_index] and not true_slip)
            push_active = bool(
                push_start is not None and push_end is not None
                and push_start <= current_time <= push_end
            )
            state = "TRUE SLIP" if true_slip else "OBJECT LOST" if lost else "STABLE HOLD" if stable else "NO HOLD"
            state_color = (255, 65, 65) if true_slip else (255, 170, 40) if lost else (60, 220, 100) if stable else (170, 170, 170)
            cv2.putText(canvas, f"Ground truth: {state}", (35, 380),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, state_color, 2, cv2.LINE_AA)
            if push_active:
                cv2.rectangle(canvas, (30, 395), (1250, 430), (245, 205, 45), -1)
                cv2.putText(canvas, "EXTERNAL PUSH ACTIVE", (490, 422),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)

            model_count = max(len(checkpoints), 1)
            column_width = (width - 70) // model_count
            for model_index, name in enumerate(checkpoints):
                probability = float(model_predictions[name][frame_index])
                alarm = bool(np.isfinite(probability) and probability >= thresholds[name])
                probability_text = (
                    "warming up" if not np.isfinite(probability)
                    else f"p={probability:.3f} thr={thresholds[name]:.2f}"
                )
                cv2.putText(
                    canvas,
                    f"{name.upper()} {probability_text} {'ALARM' if alarm else 'ok'}",
                    (35 + model_index * column_width, 465),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50 if model_count >= 3 else 0.68,
                    (255, 80, 80) if alarm else colors.get(name, (230, 230, 230)),
                    2, cv2.LINE_AA,
                )

            cv2.rectangle(canvas, (plot_left, plot_top), (plot_right, plot_bottom), (75, 75, 75), 1)
            window_start_time = max(times[0], current_time - plot_seconds)

            def plot_x(value):
                return int(plot_left + (value - window_start_time) / max(current_time - window_start_time, 1e-6) * (plot_right - plot_left))

            def plot_y(value):
                return int(plot_bottom - np.clip(value, 0.0, 1.0) * (plot_bottom - plot_top))

            visible = (times >= window_start_time) & (times <= current_time)
            visible_indices = np.flatnonzero(visible)
            for name in checkpoints:
                threshold_y = plot_y(float(thresholds[name]))
                cv2.line(canvas, (plot_left, threshold_y), (plot_right, threshold_y),
                         colors.get(name, (230, 230, 230)), 1, cv2.LINE_AA)
                points = []
                for index in visible_indices:
                    value = model_predictions[name][index]
                    if np.isfinite(value):
                        points.append((plot_x(times[index]), plot_y(float(value))))
                if len(points) >= 2:
                    cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False,
                                  colors.get(name, (230, 230, 230)), 3, cv2.LINE_AA)
            for index in visible_indices:
                if targets["slip"][index]:
                    x = plot_x(times[index])
                    cv2.line(canvas, (x, plot_bottom + 5), (x, plot_bottom + 22), (255, 55, 55), 3)
            if push_start is not None and window_start_time <= push_start <= current_time:
                x = plot_x(float(push_start))
                cv2.line(canvas, (x, plot_top), (x, plot_bottom + 25), (245, 205, 45), 2)
            cv2.putText(canvas, "slip probability (last 4 s)", (plot_left, plot_top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, "1.0", (45, plot_top + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1)
            cv2.putText(canvas, "0.0", (45, plot_bottom + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1)
            cv2.putText(canvas, "red ticks = labelled slip; yellow line = push", (plot_left, 695),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{episode_dir.name}   t={current_time:.2f}s", (970, 695),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
            writer.append_data(canvas)
    finally:
        writer.close()
        right_capture.release()
        left_capture.release()
        world_capture.release()

    report = {
        "demo": episode_dir.name,
        "output_path": str(output_path.resolve()),
        "labelled_slip_events": int(len(_run_starts(targets["slip"]))),
        "push": intervention,
        "models": single_episode_metrics,
    }
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    return output_path, report


def predict_replay_set(
    dataset_dir: Path,
    demos: Iterable[str],
    checkpoints: dict[str, Path],
    device: str = "cuda",
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Run many replay episodes while loading each model only once."""
    dataset_dir = Path(dataset_dir)
    demo_names = list(demos)
    predictions: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for name, checkpoint in checkpoints.items():
        print(f"loading {name} once for {len(demo_names)} replay(s)", flush=True)
        model, config, _ = load_trained_model(Path(checkpoint), device=device)
        model.eval()
        predictions[name] = {}
        for index, demo_name in enumerate(demo_names, start=1):
            cache_path = dataset_dir / demo_name / CACHE_FILENAME
            if not cache_path.is_file():
                build_episode_cache(dataset_dir / demo_name)
            predictions[name][demo_name] = predict_episode(
                model, cache_path, config.window_len, device=device, use_amp=config.use_amp
            )
            if index % 10 == 0 or index == len(demo_names):
                print(f"  {name}: {index}/{len(demo_names)}", flush=True)
        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return predictions
