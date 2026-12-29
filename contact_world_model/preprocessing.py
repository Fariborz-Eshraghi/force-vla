"""Convert saved T3 tactile rollouts into compact, aligned 96x96 episode caches."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .data import CACHE_FILENAME, build_or_update_manifest

CACHE_RESOLUTION = 96
LEAD_IN_FRAMES = 30  # approximately one second at 30 Hz


def discover_episodes(dataset_dir: Path) -> tuple[list[Path], list[Path]]:
    dataset_dir = Path(dataset_dir)
    real = sorted(
        path
        for path in dataset_dir.glob("demo_*")
        if path.is_dir()
        and path.name.removeprefix("demo_").isdigit()
        and (path / "closed_loop_log.json").is_file()
    )
    dropo = sorted(
        path
        for path in dataset_dir.glob("dropo_demo_*")
        if path.is_dir() and (path / "closed_loop_log.json").is_file()
    )
    return real, dropo


def _expand_gripper(records: list[dict], n_frames: int) -> np.ndarray:
    output = np.zeros(n_frames, dtype=np.float32)
    filled = np.zeros(n_frames, dtype=bool)
    for record in records:
        start = max(0, int(record["tactile_frame_start"]))
        end = min(n_frames, int(record["tactile_frame_end_exclusive"]))
        if end > start:
            output[start:end] = float(record["gripper_after_per_finger_m"])
            filled[start:end] = True
    if filled.any():
        output[: np.argmax(filled)] = output[np.argmax(filled)]
    for index in range(1, n_frames):
        if not filled[index]:
            output[index] = output[index - 1]
    return output


def _read_resized(video_path: Path, start: int, end: int, resolution: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = np.empty((end - start, resolution, resolution, 3), dtype=np.uint8)
    try:
        for output_index, frame_index in enumerate(range(start, end)):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"{video_path}: decode stopped at frame {frame_index}")
            resized = cv2.resize(frame, (resolution, resolution), interpolation=cv2.INTER_AREA)
            frames[output_index] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    return frames


def build_episode_cache(
    demo_dir: Path,
    resolution: int = CACHE_RESOLUTION,
    lead_in_frames: int = LEAD_IN_FRAMES,
    overwrite: bool = False,
) -> dict | None:
    demo_dir = Path(demo_dir)
    cache_path = demo_dir / CACHE_FILENAME
    log = json.loads((demo_dir / "closed_loop_log.json").read_text())
    ground_truth_path = demo_dir / "slip_ground_truth.npz"
    if not ground_truth_path.is_file():
        return None

    with np.load(ground_truth_path) as archive:
        ground_truth = {key: archive[key] for key in archive.files}
    with np.load(demo_dir / "right" / "fots_quantitative_data.npz") as archive:
        right = {key: archive[key] for key in archive.files}
    with np.load(demo_dir / "left" / "fots_quantitative_data.npz") as archive:
        left = {key: archive[key] for key in archive.files}

    n_frames = len(ground_truth["sim_time_s"])
    if not (len(right["active_taxel_count"]) == n_frames == len(left["active_taxel_count"])):
        raise ValueError(f"{demo_dir.name}: tactile/ground-truth frame counts disagree")
    right_contact = right["active_taxel_count"] > 0
    left_contact = left["active_taxel_count"] > 0
    contact_indices = np.flatnonzero(right_contact | left_contact)
    first_contact = int(contact_indices[0]) if len(contact_indices) else 0
    trim_start = max(0, first_contact - lead_in_frames)
    metadata = {
        "demo": demo_dir.name,
        "n_frames_total": n_frames,
        "trim_start": trim_start,
        "trim_end": n_frames,
        "n_frames_cached": n_frames - trim_start,
    }
    if cache_path.is_file() and not overwrite:
        with np.load(cache_path) as existing:
            compatible = {"right_marker_flow", "left_marker_flow"}.issubset(existing.files)
        if compatible:
            metadata["cached"] = "existing"
            return metadata
        print(f"{demo_dir.name}: upgrading legacy RGB-only cache with marker flow")

    right_rgb = _read_resized(
        demo_dir / "right" / "fots_tactile_rgb.mp4", trim_start, n_frames, resolution
    )
    left_rgb = _read_resized(
        demo_dir / "left" / "fots_tactile_rgb.mp4", trim_start, n_frames, resolution
    )
    right_marker_flow = _read_resized(
        demo_dir / "right" / "fots_marker_flow.mp4", trim_start, n_frames, resolution
    )
    left_marker_flow = _read_resized(
        demo_dir / "left" / "fots_marker_flow.mp4", trim_start, n_frames, resolution
    )
    gripper = _expand_gripper(log["records"], n_frames)
    selection = slice(trim_start, n_frames)
    np.savez_compressed(
        cache_path,
        right_rgb=right_rgb,
        left_rgb=left_rgb,
        right_marker_flow=right_marker_flow,
        left_marker_flow=left_marker_flow,
        sim_time_s=ground_truth["sim_time_s"][selection].astype(np.float32),
        controller_phase=ground_truth["controller_phase"][selection],
        holding_phase=ground_truth["holding_phase"][selection].astype(bool),
        relative_pos_mm=ground_truth["relative_pos_mm"][selection].astype(np.float32),
        relative_quat_wxyz=ground_truth["relative_quat_wxyz"][selection].astype(np.float32),
        translation_delta_mm=ground_truth["translation_delta_mm"][selection].astype(np.float32),
        rotation_delta_deg=ground_truth["rotation_delta_deg"][selection].astype(np.float32),
        slip_binary=ground_truth["slip_binary"][selection].astype(bool),
        right_contact_state=right_contact[selection],
        left_contact_state=left_contact[selection],
        right_normal_force_n=right["normal_force_n"][selection].astype(np.float32),
        left_normal_force_n=left["normal_force_n"][selection].astype(np.float32),
        gripper_opening_m=gripper[selection],
        trim_start_offset=np.int64(trim_start),
        outcome=str(log["outcome"]),
        data_source=str(log.get("data_source", "live_openvla_rollout")),
    )
    metadata["cached"] = "built"
    return metadata


def prepare_all_caches(
    dataset_dir: Path, overwrite: bool = False, progress_every: int = 100
) -> tuple[list[dict], dict]:
    dataset_dir = Path(dataset_dir)
    real, dropo = discover_episodes(dataset_dir)
    episodes = real + dropo
    metadata: list[dict] = []
    errors: list[tuple[str, str]] = []
    started = time.time()
    for index, demo_dir in enumerate(episodes, start=1):
        try:
            item = build_episode_cache(demo_dir, overwrite=overwrite)
            if item is not None:
                metadata.append(item)
        except Exception as error:  # continue to report all incompatible episodes together
            errors.append((demo_dir.name, repr(error)))
        if index % progress_every == 0:
            print(f"cached {index}/{len(episodes)} episodes in {time.time() - started:.1f}s")
    if errors:
        raise RuntimeError(f"Cache failures ({len(errors)}): {errors[:10]}")
    manifest = build_or_update_manifest(dataset_dir, force_resplit=False)
    print(
        f"Ready: {len(metadata)} episodes; train/val/test="
        f"{manifest['train_size']}/{manifest['val_size']}/{manifest['test_size']}; "
        f"elapsed={time.time() - started:.1f}s"
    )
    return metadata, manifest
