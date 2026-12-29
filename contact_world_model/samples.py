"""Look at T3 episodes as recorded: scene video, both tactile streams, and the per-frame ground truth
(slip, in-hand pose, contact force, contact state) behind the world model's targets.

Read-only: nothing here writes into the dataset folder or changes a label. Rendered videos go to
the output path the caller passes.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .data import LOST_MIN_RUN_FRAMES, derive_targets
from .preprocessing import LEAD_IN_FRAMES, _expand_gripper

TACTILE_FPS = 30  # the rate Openvla38_T3's recorder was configured with (actual period: 0.034 s)
SCENE_FPS = 10.0  # world/wrist/grasp videos: one frame per 100 ms control period
CANVAS_W, CANVAS_H = 1280, 784
TOP_H = 420  # scene + tactile panels above, full-episode timeline below
SCENE_SIZE = (480, 360)
TACTILE_SIZE = (180, 240)  # the FOTS images are 240x320 portrait
TACTILE_X = (508, 700, 892, 1084)
PANEL_Y = 54

# RGB, shared by the timeline and the live status line.
COLORS = {
    "contact": (70, 170, 210),
    "slip_binary": (250, 150, 130),
    "slip_tag": (235, 50, 50),
    "object_lost": (245, 180, 40),
    "stable": (70, 200, 100),
    "idle": (170, 170, 170),
    "right": (240, 90, 90),
    "left": (90, 150, 245),
    "text": (230, 230, 230),
}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) frame of every True run."""
    mask = np.asarray(mask, dtype=bool)
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    return list(zip(starts.tolist(), ends.tolist()))


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _load_labels(demo_dir: Path) -> dict[str, np.ndarray]:
    """slip_ground_truth.npz plus both pads' contact/force, full episode length (no cache trim)."""
    with np.load(demo_dir / "slip_ground_truth.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    for side in ("right", "left"):
        with np.load(demo_dir / side / "fots_quantitative_data.npz") as archive:
            # Same contact definition as preprocessing.build_episode_cache.
            data[f"{side}_contact_state"] = archive["active_taxel_count"] > 0
            data[f"{side}_normal_force_n"] = archive["normal_force_n"]
    return data


@lru_cache(maxsize=4)
def _results_rows(dataset_dir: str) -> dict[str, dict]:
    """results.csv / results_dropo.csv rows (randomization, push) keyed by demo folder name."""
    rows = {}
    for name in ("results.csv", "results_dropo.csv"):
        path = Path(dataset_dir) / name
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row.get("dataset_dir"):
                        rows[Path(row["dataset_dir"]).name] = row
    return rows


def label_summary(dataset_dir: Path) -> dict:
    """The slip thresholds stored in every episode, and how many frames each label marks."""
    dataset_dir = Path(dataset_dir)
    thresholds: Counter = Counter()
    holding_phases: set[str] = set()
    frame_periods: list[float] = []
    sources = {"original": Counter(), "generated": Counter()}
    for demo_dir in sorted(dataset_dir.glob("demo_*")) + sorted(dataset_dir.glob("dropo_demo_*")):
        if not (demo_dir / "slip_ground_truth.npz").is_file():
            continue
        data = _load_labels(demo_dir)
        key = (
            float(data["slip_window_s"]),
            float(data["slip_translation_threshold_mm"]),
            float(data["slip_rotation_threshold_deg"]),
        )
        thresholds[key] += 1
        holding = data["holding_phase"].astype(bool)
        holding_phases.update(np.unique(data["controller_phase"][holding]).tolist())
        if len(frame_periods) < 20:
            frame_periods.append(float(np.median(np.diff(data["sim_time_s"]))))
        slip = data["slip_binary"].astype(bool)
        tag = derive_targets(data)["slip"]
        row = sources["generated" if demo_dir.name.startswith("dropo_") else "original"]
        row["demos"] += 1
        row["holding_frames"] += int(holding.sum())
        row["slip_binary_frames"] += int(slip.sum())
        row["tag_frames"] += int(tag.sum())
        row["tag_events"] += len(_runs(tag))
        row["demos_with_tag"] += int(tag.any())
    return {
        "thresholds": thresholds,
        "holding_phases": sorted(holding_phases),
        "frame_period_s": float(np.median(frame_periods)),
        "sources": sources,
    }


def format_label_summary(summary: dict) -> str:
    total = sum(summary["thresholds"].values())
    lines = []
    for (window_s, translation_mm, rotation_deg), count in summary["thresholds"].most_common():
        window_frames = max(1, round(window_s * TACTILE_FPS))
        lines += [
            f"Slip rule stored in slip_ground_truth.npz ({count} of {total} demos):",
            f"  slip_binary = controller in a holding phase ({', '.join(summary['holding_phases'])})",
            f"                AND (in-hand displacement > {translation_mm:g} mm"
            f"  OR  in-hand rotation > {rotation_deg:g} deg)",
            f"                measured over a rolling {window_s:g} s window = {window_frames} tactile "
            f"frames ({window_frames * summary['frame_period_s']:.3f} s at "
            f"{summary['frame_period_s'] * 1000:.0f} ms/frame)",
        ]
    lines += [
        "  slip TAG the world model trains on (data.derive_targets) = slip_binary AND (right OR left "
        "pad in contact)",
        "",
        f"{'':10s}{'demos':>7s}{'holding fr':>12s}{'slip_binary fr':>16s}{'no contact':>12s}"
        f"{'slip TAG fr':>13s}{'TAG events':>12s}{'demos w/ TAG':>14s}",
    ]
    for source, row in summary["sources"].items():
        no_contact = 1.0 - row["tag_frames"] / max(row["slip_binary_frames"], 1)
        lines.append(
            f"{source:10s}{row['demos']:7,d}{row['holding_frames']:12,d}"
            f"{row['slip_binary_frames']:16,d}{no_contact:12.1%}{row['tag_frames']:13,d}"
            f"{row['tag_events']:12,d}{row['demos_with_tag']:14,d}"
        )
    lines.append("('no contact' = slip_binary frames where neither pad touches the cube, i.e. after a "
                 "drop; they are not slip tags)")
    return "\n".join(lines)


def choose_samples(
    dataset_dir: Path,
    manifest: dict,
    per_source: int = 5,
    with_slip: int = 3,
    seed: int = 0,
    split: str = "train",
) -> dict[str, list[str]]:
    """Random demos from one split per source; `with_slip` of each have >= 1 in-contact slip tag.

    Defaults to the train split so the sealed validation/test demos stay unseen while labels are
    being inspected or re-thresholded.
    """
    dataset_dir = Path(dataset_dir)
    rng = np.random.default_rng(seed)
    chosen = {}
    for source, is_dropo in (("original", False), ("generated", True)):
        names = sorted(
            episode["demo"]
            for episode in manifest["episodes"]
            if episode["split"] == split and (episode["data_source"] == "dropo_replay") == is_dropo
        )
        rng.shuffle(names)
        tagged, untagged, spare = [], [], []
        for name in names:
            if len(tagged) >= with_slip and len(untagged) >= per_source - with_slip:
                break
            has_tag = bool(derive_targets(_load_labels(dataset_dir / name))["slip"].any())
            bucket, room = (tagged, with_slip) if has_tag else (untagged, per_source - with_slip)
            (bucket if len(bucket) < room else spare).append(name)
        picked = tagged + untagged
        chosen[source] = picked + spare[: per_source - len(picked)]
    return chosen


def load_episode(dataset_dir: Path, demo: str, manifest: dict | None = None) -> dict:
    """Everything recorded for one demo (full length) plus the targets the world model derives."""
    dataset_dir = Path(dataset_dir)
    demo_dir = dataset_dir / demo
    data = _load_labels(demo_dir)
    targets = derive_targets(data)
    log = json.loads((demo_dir / "closed_loop_log.json").read_text())
    grasp = json.loads((demo_dir / "grasp_pose.json").read_text())
    row = _results_rows(str(dataset_dir)).get(demo, {})
    times = np.asarray(data["sim_time_s"], dtype=np.float64)
    n_frames = len(times)

    split = None
    if manifest is not None:
        split = {episode["demo"]: episode["split"] for episode in manifest["episodes"]}.get(demo)
        if split is None and any(e["demo"] == demo for e in manifest.get("excluded_episodes", [])):
            split = "excluded"

    contact_frames = np.flatnonzero(targets["contact"])
    cache_start = max(0, int(contact_frames[0]) - LEAD_IN_FRAMES) if len(contact_frames) else 0

    in_hand_pos = np.asarray(data["relative_pos_mm"], dtype=np.float64)
    drift = np.full(n_frames, np.nan)
    if grasp.get("grasp_established"):
        after_grasp = times >= float(grasp["grasp_established_time_s"]) - 1e-9
        drift[after_grasp] = np.linalg.norm(
            in_hand_pos[after_grasp] - np.asarray(grasp["relative_pos_mm"]), axis=1
        )

    def number(key):
        value = row.get(key, "")
        return float(value) if value not in ("", None) else None

    return {
        "demo": demo,
        "source": "generated" if log.get("data_source") == "dropo_replay" else "original",
        "seed_demo": log.get("dropo_seed_demo"),
        "split": split,
        "outcome": log.get("outcome"),
        "termination": log.get("rollout_termination_reason"),
        "randomization": {
            "torsional_friction": number("torsional_friction"),
            "cube_mass_scale": number("cube_mass_scale"),
            "grip_lock_extra_margin": number("grip_lock_extra_margin"),
            "external_push": row.get("perturbation_applied") == "True",
        },
        "thresholds": {
            "window_s": float(data["slip_window_s"]),
            "translation_mm": float(data["slip_translation_threshold_mm"]),
            "rotation_deg": float(data["slip_rotation_threshold_deg"]),
        },
        "grasp_pose": grasp,
        "cache_start": cache_start,
        "time_s": times,
        "phase": np.asarray(data["controller_phase"]),
        "holding": np.asarray(data["holding_phase"], dtype=bool),
        "right_contact": np.asarray(data["right_contact_state"], dtype=bool),
        "left_contact": np.asarray(data["left_contact_state"], dtype=bool),
        "contact": targets["contact"],
        "right_force_n": np.asarray(data["right_normal_force_n"], dtype=np.float64),
        "left_force_n": np.asarray(data["left_normal_force_n"], dtype=np.float64),
        "translation_delta_mm": np.asarray(data["translation_delta_mm"], dtype=np.float64),
        "rotation_delta_deg": np.asarray(data["rotation_delta_deg"], dtype=np.float64),
        "slip_binary": np.asarray(data["slip_binary"], dtype=bool),
        "slip_tag": targets["slip"],
        "object_lost": targets["object_lost"],
        "stable_hold": targets["pose_mask"] & ~targets["slip"],
        "onset": targets["onset"],
        "in_hand_pos_mm": in_hand_pos,
        "in_hand_quat_wxyz": np.asarray(data["relative_quat_wxyz"], dtype=np.float64),
        "drift_from_grasp_mm": drift,
        "gripper_opening_m": _expand_gripper(log["records"], n_frames),
    }


def describe_episode(episode: dict, max_events: int = 8) -> str:
    times = episode["time_s"]
    n_frames = len(times)
    if episode["source"] == "generated":
        source = f"generated: DROPO replay of {episode['seed_demo']}'s OpenVLA actions"
    else:
        source = "original: live OpenVLA-OFT D3 rollout"
    randomization = episode["randomization"]
    lines = [
        f"{episode['demo']}  |  {source}  |  split={episode['split']}  |  "
        f"outcome={episode['outcome']} ({episode['termination']})",
        f"  {n_frames} tactile frames ({times[-1] - times[0]:.1f} s); training cache starts at frame "
        f"{episode['cache_start']} (1 s before first contact)",
    ]
    if randomization["torsional_friction"] is not None:
        lines.append(
            f"  randomization: torsional friction {randomization['torsional_friction']:.3f}, "
            f"cube mass x{randomization['cube_mass_scale']:.2f}, grip-lock margin "
            f"{randomization['grip_lock_extra_margin']:+.3f}, external push: "
            f"{'yes' if randomization['external_push'] else 'no'}"
        )
    grasp = episode["grasp_pose"]
    if grasp.get("grasp_established"):
        position = ", ".join(f"{value:.1f}" for value in grasp["relative_pos_mm"])
        lines.append(
            f"  grasp pose (hand frame) at t={grasp['grasp_established_time_s']:.2f} s: "
            f"position [{position}] mm"
        )
    else:
        lines.append("  grasp pose: never established")
    lines.append(
        f"  frames: holding {episode['holding'].sum()}, pad contact {episode['contact'].sum()}, "
        f"stable hold {episode['stable_hold'].sum()}, object lost {episode['object_lost'].sum()}"
    )
    slip_binary, slip_tag = episode["slip_binary"], episode["slip_tag"]
    no_contact = int((slip_binary & ~episode["contact"]).sum())
    lines.append(
        f"  slip_binary (saved label): {_count(int(slip_binary.sum()), 'frame')}, "
        f"{_count(len(_runs(slip_binary)), 'run')}"
        + (f"; {no_contact} of those frames have no pad contact (cube already out of the fingers)"
           if no_contact else "")
    )
    events = _runs(slip_tag)
    lines.append(
        f"  slip TAG (trained on): {_count(int(slip_tag.sum()), 'frame')}, "
        f"{_count(len(events), 'event')}"
    )
    for number, (first, last) in enumerate(events[:max_events], start=1):
        span = slice(first, last + 1)
        frames = f"frame {first}" if first == last else f"frames {first}-{last}"
        lines.append(
            f"    event {number}: {frames} (t={times[first]:.2f} s, {episode['phase'][first]}): "
            f"peak dpos {episode['translation_delta_mm'][span].max():.1f} mm, "
            f"drot {episode['rotation_delta_deg'][span].max():.1f} deg; contact R/L "
            f"{int(episode['right_contact'][first])}/{int(episode['left_contact'][first])}, "
            f"gripper {episode['gripper_opening_m'][first] * 1000:.1f} mm/finger"
        )
    if len(events) > max_events:
        lines.append(f"    ... {len(events) - max_events} more")
    return "\n".join(lines)


def _timeline_image(episode: dict) -> tuple[np.ndarray, callable, tuple[int, int]]:
    """Full-episode label/measurement strips, drawn once; the video only moves a cursor over it."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    times = episode["time_s"]
    frame_period = float(np.median(np.diff(times)))
    thresholds = episode["thresholds"]
    width_px, height_px = CANVAS_W, CANVAS_H - TOP_H
    figure = Figure(figsize=(width_px / 100, height_px / 100), dpi=100, facecolor="#121212")
    FigureCanvasAgg(figure)
    axes = figure.subplots(5, 1, sharex=True, gridspec_kw={"height_ratios": [1.5, 1, 1, 1, 1]})
    figure.subplots_adjust(left=0.1, right=0.985, top=0.975, bottom=0.1, hspace=0.2)

    def rgb(name, alpha=1.0):
        return (*[channel / 255 for channel in COLORS[name]], alpha)

    min_width = 3.0 * (times[-1] - times[0]) / width_px  # keep one-frame blips visible
    for axis in axes:
        axis.set_facecolor("#1b1b1b")
        axis.tick_params(colors="#bbbbbb", labelsize=7, length=2)
        for spine in axis.spines.values():
            spine.set_color("#555555")
        for first, last in _runs(episode["holding"]):
            axis.axvspan(times[first], times[last] + frame_period, color=(0.3, 0.5, 0.95, 0.13), lw=0)
        if episode["cache_start"] > 0:
            axis.axvspan(times[0], times[episode["cache_start"]], color=(0.6, 0.6, 0.6, 0.12), lw=0)

    lanes = (
        ("contact", "pad contact"),
        ("slip_binary", "slip_binary"),
        ("slip_tag", "slip TAG"),
        ("object_lost", "object lost"),
    )
    for lane, (key, _) in enumerate(lanes):
        y = len(lanes) - 1 - lane
        segments = [
            (times[first] - frame_period / 2, max((last - first + 1) * frame_period, min_width))
            for first, last in _runs(episode[key])
        ]
        if segments:
            axes[0].broken_barh(segments, (y - 0.35, 0.7), facecolors=[rgb(key)])
    axes[0].set_yticks(range(len(lanes)))
    axes[0].set_yticklabels([label for _, label in reversed(lanes)])
    for tick, (key, _) in zip(axes[0].get_yticklabels(), reversed(lanes)):
        tick.set_color(rgb(key))
    axes[0].set_ylim(-0.6, len(lanes) - 0.4)

    strips = (
        (axes[1], episode["translation_delta_mm"], thresholds["translation_mm"], "dpos (mm)", "#c79bff"),
        (axes[2], episode["rotation_delta_deg"], thresholds["rotation_deg"], "drot (deg)", "#ffb86b"),
    )
    for axis, values, threshold, label, color in strips:
        axis.plot(times, values, color=color, lw=0.9)
        axis.axhline(threshold, color="white", lw=0.8, ls="--")
        axis.text(times[-1], threshold, f" {threshold:g} ", color="white", fontsize=6.5,
                  ha="right", va="bottom")
        axis.set_ylim(0, 3 * threshold)
        axis.set_ylabel(label, color="#cccccc", fontsize=7)

    # Same units and range: a cube sliding out shows as drift rising; fingers closing on nothing
    # (cube gone) shows as the opening falling from ~34 mm to ~0.
    axes[3].plot(times, episode["drift_from_grasp_mm"], color="#7fd7c4", lw=0.9,
                 label="cube drift from grasp pose")
    axes[3].plot(times, episode["gripper_opening_m"] * 1000.0, color="#dddddd", lw=0.8, ls=":",
                 label="gripper opening / finger")
    axes[3].set_ylim(0, 40)
    axes[3].set_ylabel("mm", color="#cccccc", fontsize=7)

    axes[4].plot(times, episode["right_force_n"], color=rgb("right"), lw=0.9, label="right pad")
    axes[4].plot(times, episode["left_force_n"], color=rgb("left"), lw=0.9, label="left pad")
    force_top = np.nanpercentile(np.r_[episode["right_force_n"], episode["left_force_n"]], 99.5)
    axes[4].set_ylim(0, max(2.5, 1.15 * force_top))
    axes[4].set_ylabel("force (N)", color="#cccccc", fontsize=7)
    for axis in axes[3:]:
        legend = axis.legend(loc="upper right", fontsize=6.5, frameon=False, ncol=2)
        for text in legend.get_texts():
            text.set_color("#cccccc")
    axes[4].set_xlim(times[0], times[-1])
    axes[4].set_xlabel(
        f"simulation time (s)    blue = holding phase (slip evaluated)    grey = before the training "
        f"cache    dpos/drot = change over the {thresholds['window_s']:g} s slip window, "
        f"dashed = threshold", color="#bbbbbb", fontsize=7,
    )

    figure.canvas.draw()
    image = np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()
    (x0, _), (x1, _) = axes[-1].transData.transform([(times[0], 0.0), (times[-1], 0.0)])
    top = int(height_px - axes[0].get_window_extent().y1)
    bottom = int(height_px - axes[-1].get_window_extent().y0)

    def time_to_x(value: float) -> int:
        return int(round(x0 + (value - times[0]) / (times[-1] - times[0]) * (x1 - x0)))

    return image, time_to_x, (top, bottom)


def _status(episode: dict, index: int) -> tuple[str, tuple[int, int, int]]:
    if episode["slip_tag"][index]:
        return "SLIP TAG = 1   (slip_binary = 1 and a pad touches the cube)", COLORS["slip_tag"]
    if episode["slip_binary"][index]:
        return "slip_binary = 1 but NO pad contact -> not a slip tag", COLORS["slip_binary"]
    if episode["object_lost"][index]:
        return "OBJECT LOST   (holding phase, neither pad in contact)", COLORS["object_lost"]
    if episode["stable_hold"][index]:
        return "STABLE HOLD   (holding + contact, no slip)", COLORS["stable"]
    if episode["holding"][index]:
        return f"holding phase, brief no-contact gap (< {LOST_MIN_RUN_FRAMES} frames)", COLORS["idle"]
    return f"not holding (phase: {episode['phase'][index]})", COLORS["idle"]


def render_episode_video(
    episode: dict,
    dataset_dir: Path,
    output_path: Path,
    scene_video: str = "world.mp4",
    fps: int = 30,
) -> Path:
    """One synchronized video: scene camera, 4 tactile streams, live labels, full-episode timeline.

    ``.webm`` (VP9) plays inside VS Code notebooks, whose player lacks H.264; ``.mp4`` (H.264)
    suits external players.
    """
    import cv2
    import imageio.v2 as imageio

    demo_dir = Path(dataset_dir) / episode["demo"]
    times = episode["time_s"]
    timeline, time_to_x, (cursor_top, cursor_bottom) = _timeline_image(episode)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tactile_streams = (
        ("right/fots_tactile_rgb.mp4", "R tactile RGB"),
        ("left/fots_tactile_rgb.mp4", "L tactile RGB"),
        ("right/fots_marker_flow.mp4", "R marker flow"),
        ("left/fots_marker_flow.mp4", "L marker flow"),
    )
    video_names = [scene_video, *(name for name, _ in tactile_streams)]
    scene, *tactile = captures = [cv2.VideoCapture(str(demo_dir / name)) for name in video_names]
    for capture, name in zip(captures, video_names):
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {demo_dir / name}")

    font = cv2.FONT_HERSHEY_SIMPLEX
    base = np.full((CANVAS_H, CANVAS_W, 3), 18, dtype=np.uint8)
    base[TOP_H:] = timeline
    if episode["source"] == "generated":
        title = f"{episode['demo']}  |  generated (DROPO replay of {episode['seed_demo']})"
    else:
        title = f"{episode['demo']}  |  original OpenVLA-OFT rollout"
    title += f"  |  outcome={episode['outcome']}"
    cv2.putText(base, title, (12, 24), font, 0.62, COLORS["text"], 2, cv2.LINE_AA)
    scene_label = "third-person camera" if scene_video == "world.mp4" else "scene camera"
    cv2.putText(base, f"{scene_label} ({scene_video}, 10 Hz)", (12, 46), font, 0.5,
                COLORS["text"], 1, cv2.LINE_AA)
    for x, (_, label) in zip(TACTILE_X, tactile_streams):
        cv2.putText(base, label, (x, 46), font, 0.5, COLORS["text"], 1, cv2.LINE_AA)

    thresholds = episode["thresholds"]
    scene_rgb = np.zeros((SCENE_SIZE[1], SCENE_SIZE[0], 3), dtype=np.uint8)
    scene_index, scene_done = -1, False
    tactile_rgb = [np.zeros((TACTILE_SIZE[1], TACTILE_SIZE[0], 3), dtype=np.uint8) for _ in tactile]
    if output_path.suffix == ".webm":
        codec = "libvpx-vp9"
        params = ["-crf", "50", "-b:v", "0", "-deadline", "realtime", "-cpu-used", "8", "-row-mt", "1"]
    else:
        codec = "libx264"
        params = ["-crf", "30", "-preset", "veryfast", "-movflags", "+faststart"]
    writer = imageio.get_writer(
        output_path, fps=fps, codec=codec, quality=None, pixelformat="yuv420p",
        macro_block_size=16, ffmpeg_params=params,
    )
    try:
        for index, current_time in enumerate(times):
            # The scene camera starts at the first tactile frame and advances every 100 ms.
            wanted = int(round((current_time - times[0]) * SCENE_FPS))
            while not scene_done and scene_index < wanted:
                ok, frame = scene.read()
                if not ok:
                    scene_done = True
                    break
                scene_index += 1
                scene_rgb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), SCENE_SIZE,
                                       interpolation=cv2.INTER_AREA)
            for stream, capture in enumerate(tactile):
                ok, frame = capture.read()
                if ok:
                    tactile_rgb[stream] = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                                     TACTILE_SIZE, interpolation=cv2.INTER_AREA)

            canvas = base.copy()
            canvas[PANEL_Y:PANEL_Y + SCENE_SIZE[1], 12:12 + SCENE_SIZE[0]] = scene_rgb
            for x, image in zip(TACTILE_X, tactile_rgb):
                canvas[PANEL_Y:PANEL_Y + TACTILE_SIZE[1], x:x + TACTILE_SIZE[0]] = image
            cv2.putText(canvas, f"t={current_time:5.2f} s  frame {index}/{len(times) - 1}",
                        (1000, 24), font, 0.55, COLORS["text"], 1, cv2.LINE_AA)

            status, color = _status(episode, index)
            y = PANEL_Y + TACTILE_SIZE[1] + 32
            cv2.putText(canvas, status, (TACTILE_X[0], y), font, 0.6, color, 2, cv2.LINE_AA)
            position = ", ".join(f"{value:.0f}" for value in episode["in_hand_pos_mm"][index])
            details = (
                f"phase={episode['phase'][index]}   contact R/L="
                f"{int(episode['right_contact'][index])}/{int(episode['left_contact'][index])}   "
                f"force R/L={episode['right_force_n'][index]:.2f}/"
                f"{episode['left_force_n'][index]:.2f} N",
                f"dpos={episode['translation_delta_mm'][index]:5.1f} mm "
                f"(thr {thresholds['translation_mm']:g})   "
                f"drot={episode['rotation_delta_deg'][index]:5.1f} deg "
                f"(thr {thresholds['rotation_deg']:g})   "
                f"gripper={episode['gripper_opening_m'][index] * 1000:.1f} mm/finger",
                f"in-hand position (hand frame) = [{position}] mm",
            )
            for line_number, text in enumerate(details, start=1):
                cv2.putText(canvas, text, (TACTILE_X[0], y + 26 * line_number), font, 0.47,
                            COLORS["text"], 1, cv2.LINE_AA)

            x = time_to_x(current_time)
            cv2.line(canvas, (x, TOP_H + cursor_top), (x, TOP_H + cursor_bottom), (255, 255, 255), 1)
            writer.append_data(canvas)
    finally:
        writer.close()
        for capture in captures:
            capture.release()
    return output_path
