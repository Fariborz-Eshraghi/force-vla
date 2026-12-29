#!/usr/bin/env python3
"""Generate visual, teacher-forced diagnostics for held-out OpenVLA episodes."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


EXPERT_COLOR = (24, 160, 88)
MODEL_COLOR = (220, 58, 62)
TEXT_COLOR = (235, 238, 242)
HUD_COLOR = (22, 25, 29)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--openvla-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episode-indices", type=int, nargs="+", default=[0])
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--fps", type=int, default=10)
    return parser.parse_args()


def load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def decode_instruction(value: object) -> str:
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value).strip().lower()


def phase_boundaries(actions: np.ndarray, cube_xyz: np.ndarray) -> dict[str, int]:
    count = len(actions)
    gripper = actions[:, 6]
    closed = np.flatnonzero(gripper <= 0.5)
    close_start = int(closed[0]) if len(closed) else max(1, count // 3)

    reopened = np.flatnonzero((np.arange(count) > close_start) & (gripper > 0.5))
    release_start = int(reopened[0]) if len(reopened) else count - 1

    base_z = float(np.median(cube_xyz[: max(1, min(5, count)), 2]))
    lifted = np.flatnonzero(
        (np.arange(count) >= close_start)
        & (np.arange(count) < release_start)
        & (cube_xyz[:, 2] >= base_z + 0.012)
    )
    lift_start = int(lifted[0]) if len(lifted) else min(close_start + 1, release_start)
    return {
        "close_start": close_start,
        "lift_start": lift_start,
        "release_start": release_start,
    }


def phase_name(step_index: int, bounds: dict[str, int]) -> str:
    if step_index < bounds["close_start"]:
        return "APPROACH"
    if step_index < bounds["lift_start"]:
        return "GRASP"
    if step_index < bounds["release_start"]:
        return "LIFT / TRANSPORT"
    return "RELEASE"


def gripper_state_mismatch(expert: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Ignore tiny threshold-crossing differences during gradual finger motion."""
    class_differs = (expert > 0.5) != (predicted > 0.5)
    return class_differs & (np.abs(expert - predicted) >= 0.10)


def integrated_path(start_xyz: np.ndarray, actions: np.ndarray) -> np.ndarray:
    path = np.empty((len(actions), 3), dtype=np.float64)
    path[0] = start_xyz
    if len(actions) > 1:
        path[1:] = start_xyz + np.cumsum(actions[:-1, :3], axis=0)
    return path


def add_phase_spans(ax: plt.Axes, bounds: dict[str, int], count: int) -> None:
    spans = [
        (0, bounds["close_start"], "#d9ead3"),
        (bounds["close_start"], bounds["lift_start"], "#fff2cc"),
        (bounds["lift_start"], bounds["release_start"], "#d9eaf7"),
        (bounds["release_start"], count - 1, "#eadcf1"),
    ]
    for start, end, color in spans:
        if end > start:
            ax.axvspan(start, end, color=color, alpha=0.35, linewidth=0)


def save_path_plot(
    output_path: Path,
    episode_index: int,
    states: np.ndarray,
    cube_xyz: np.ndarray,
    target_xyz: np.ndarray,
    expert_actions: np.ndarray,
    predicted_actions: np.ndarray,
    bounds: dict[str, int],
) -> None:
    expert_path = states[:, :3]
    predicted_path = integrated_path(expert_path[0], predicted_actions)
    steps = np.arange(len(expert_actions))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle(
        f"Held-out episode {episode_index:03d}: expert demonstration vs OpenVLA prediction\n"
        "Teacher-forced images; the red path is a divergence diagnostic, not a closed-loop rollout",
        fontsize=14,
    )

    ax = axes[0, 0]
    ax.plot(expert_path[:, 0], expert_path[:, 1], color="#18a058", lw=2.4, label="Expert observed EE")
    ax.plot(predicted_path[:, 0], predicted_path[:, 1], color="#dc3a3e", lw=2.0, label="Model dead-reckoned EE")
    ax.plot(cube_xyz[:, 0], cube_xyz[:, 1], color="#376fd0", lw=2.0, label="Cube")
    ax.scatter(target_xyz[0, 0], target_xyz[0, 1], marker="*", s=170, color="#7b3fb4", label="Target")
    ax.scatter(expert_path[0, 0], expert_path[0, 1], marker="o", s=55, color="#20242a", label="Start")
    ax.set(title="Top view", xlabel="x (m)", ylabel="y (m)")
    ax.axis("equal")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(expert_path[:, 0], expert_path[:, 2], color="#18a058", lw=2.4, label="Expert observed EE")
    ax.plot(predicted_path[:, 0], predicted_path[:, 2], color="#dc3a3e", lw=2.0, label="Model dead-reckoned EE")
    ax.plot(cube_xyz[:, 0], cube_xyz[:, 2], color="#376fd0", lw=2.0, label="Cube")
    ax.scatter(target_xyz[0, 0], target_xyz[0, 2], marker="*", s=170, color="#7b3fb4", label="Target")
    ax.set(title="Side view", xlabel="x (m)", ylabel="z (m)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    add_phase_spans(ax, bounds, len(steps))
    axis_labels = ("dx", "dy", "dz")
    axis_colors = ("#376fd0", "#a0459b", "#e08b2c")
    for axis_index, (label, color) in enumerate(zip(axis_labels, axis_colors)):
        ax.plot(steps, expert_actions[:, axis_index] * 1000, color=color, lw=2.0, label=f"Expert {label}")
        ax.plot(
            steps,
            predicted_actions[:, axis_index] * 1000,
            color=color,
            lw=1.4,
            linestyle="--",
            label=f"Model {label}",
        )
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set(title="Translation commands", xlabel="Demonstration step", ylabel="Delta (mm)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)

    ax = axes[1, 1]
    add_phase_spans(ax, bounds, len(steps))
    ax.plot(steps, expert_actions[:, 6], color="#18a058", lw=2.4, label="Expert gripper")
    ax.plot(steps, predicted_actions[:, 6], color="#dc3a3e", lw=2.0, linestyle="--", label="Model gripper")
    ax.axhline(0.5, color="#20242a", lw=1.0, linestyle=":", label="Open/closed threshold")
    mismatch = gripper_state_mismatch(expert_actions[:, 6], predicted_actions[:, 6])
    ax.fill_between(steps, 0, 1, where=mismatch, color="#dc3a3e", alpha=0.12, step="mid", label="Class mismatch")
    ax.set(title="Gripper behavior", xlabel="Demonstration step", ylabel="Command", ylim=(-0.05, 1.05))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_rotation_plot(
    output_path: Path,
    episode_index: int,
    expert_actions: np.ndarray,
    predicted_actions: np.ndarray,
    bounds: dict[str, int],
) -> dict[str, dict[str, float]]:
    """Plot world-frame rotation-vector components in degrees per policy step."""
    steps = np.arange(len(expert_actions))
    axes_spec = (
        (3, "roll"),
        (4, "pitch"),
        (5, "yaw"),
    )
    metrics: dict[str, dict[str, float]] = {}

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(13, 10),
        sharex=True,
        constrained_layout=True,
    )
    fig.suptitle(
        f"Held-out episode {episode_index:03d}: rotational action commands\n"
        "World-frame rotation-vector components; solid green = test demo, "
        "dashed red = fine-tuned model",
        fontsize=14,
    )

    for ax, (action_index, axis_name) in zip(axes, axes_spec):
        expert_deg = np.rad2deg(expert_actions[:, action_index])
        predicted_deg = np.rad2deg(predicted_actions[:, action_index])
        expert_max = float(np.max(np.abs(expert_deg)))
        predicted_max = float(np.max(np.abs(predicted_deg)))
        mae = float(np.mean(np.abs(expert_deg - predicted_deg)))
        metrics[axis_name] = {
            "test_demo_max_abs_deg": expert_max,
            "model_max_abs_deg": predicted_max,
            "mae_deg": mae,
        }

        add_phase_spans(ax, bounds, len(steps))
        ax.plot(
            steps,
            expert_deg,
            color="#18a058",
            lw=2.2,
            label=f"Test demo d{axis_name}",
        )
        ax.plot(
            steps,
            predicted_deg,
            color="#dc3a3e",
            lw=1.8,
            linestyle="--",
            label=f"Fine-tuned model d{axis_name}",
        )
        ax.axhline(0.0, color="#555555", lw=0.8)
        limit = max(0.25, 1.15 * max(expert_max, predicted_max))
        ax.set_ylim(-limit, limit)
        ax.set_title(
            f"Delta {axis_name.capitalize()} | "
            f"test max |delta| = {expert_max:.3f} deg, "
            f"model max |delta| = {predicted_max:.3f} deg, "
            f"MAE = {mae:.3f} deg"
        )
        ax.set_ylabel("Degrees / step")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=9)

    axes[-1].set_xlabel("Demonstration step (10 Hz)")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return metrics


def contact_indices(count: int, bounds: dict[str, int]) -> list[int]:
    indices = set(np.linspace(0, count - 1, min(8, count), dtype=int).tolist())
    for value in (
        bounds["close_start"] - 1,
        bounds["close_start"],
        bounds["lift_start"],
        bounds["release_start"] - 1,
        bounds["release_start"],
    ):
        indices.add(int(np.clip(value, 0, count - 1)))
    return sorted(indices)


def save_contact_sheet(
    output_path: Path,
    images: list[Image.Image],
    expert_actions: np.ndarray,
    predicted_actions: np.ndarray,
    bounds: dict[str, int],
) -> None:
    chosen = contact_indices(len(images), bounds)
    columns = 3
    rows = int(np.ceil(len(chosen) / columns))
    tile_w, image_h, text_h = 320, 240, 86
    sheet = Image.new("RGB", (columns * tile_w, rows * (image_h + text_h)), (245, 246, 248))
    font = load_font(14)
    small_font = load_font(12)

    for tile_index, step_index in enumerate(chosen):
        row, column = divmod(tile_index, columns)
        x0, y0 = column * tile_w, row * (image_h + text_h)
        frame = images[step_index].resize((tile_w, image_h), Image.Resampling.LANCZOS)
        sheet.paste(frame, (x0, y0))
        draw = ImageDraw.Draw(sheet)
        expert = expert_actions[step_index]
        predicted = predicted_actions[step_index]
        mismatch = bool(gripper_state_mismatch(expert[6], predicted[6]))
        border = MODEL_COLOR if mismatch else EXPERT_COLOR
        draw.rectangle((x0 + 1, y0 + 1, x0 + tile_w - 2, y0 + image_h - 2), outline=border, width=4)
        draw.text((x0 + 8, y0 + image_h + 5), f"step {step_index:02d}  {phase_name(step_index, bounds)}", fill=(25, 28, 32), font=font)
        draw.text(
            (x0 + 8, y0 + image_h + 30),
            f"expert dxyz: {expert[0]:+.3f} {expert[1]:+.3f} {expert[2]:+.3f}",
            fill=EXPERT_COLOR,
            font=small_font,
        )
        draw.text(
            (x0 + 8, y0 + image_h + 50),
            f"model  dxyz: {predicted[0]:+.3f} {predicted[1]:+.3f} {predicted[2]:+.3f}",
            fill=MODEL_COLOR,
            font=small_font,
        )
        draw.text(
            (x0 + 8, y0 + image_h + 68),
            f"gripper expert/model: {expert[6]:.2f} / {predicted[6]:.2f}",
            fill=(25, 28, 32),
            font=small_font,
        )

    sheet.save(output_path, quality=95)


def draw_command_bar(
    draw: ImageDraw.ImageDraw,
    center_x: int,
    y: int,
    value: float,
    scale: float,
    color: tuple[int, int, int],
) -> None:
    half_width = 72
    draw.line((center_x - half_width, y, center_x + half_width, y), fill=(92, 98, 105), width=1)
    endpoint = center_x + int(np.clip(value / scale, -1, 1) * half_width)
    draw.line((center_x, y, endpoint, y), fill=color, width=6)


def save_video(
    output_path: Path,
    episode_index: int,
    images: list[Image.Image],
    expert_actions: np.ndarray,
    predicted_actions: np.ndarray,
    bounds: dict[str, int],
    fps: int,
) -> None:
    font = load_font(15)
    small_font = load_font(12)
    width, image_h, header_h, hud_h = 640, 480, 42, 154
    count = len(images)
    translation_scale = float(
        max(
            0.005,
            np.percentile(np.abs(np.concatenate([expert_actions[:, :3], predicted_actions[:, :3]])), 97),
        )
    )
    gripper_mismatch = gripper_state_mismatch(expert_actions[:, 6], predicted_actions[:, 6])

    with imageio.get_writer(
        output_path,
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=2,
    ) as writer:
        for step_index, source in enumerate(images):
            canvas = Image.new("RGB", (width, header_h + image_h + hud_h), HUD_COLOR)
            canvas.paste(source.resize((width, image_h), Image.Resampling.LANCZOS), (0, header_h))
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (14, 11),
                f"held-out episode {episode_index:03d}   step {step_index:02d}/{count - 1:02d}   {phase_name(step_index, bounds)}",
                fill=TEXT_COLOR,
                font=font,
            )

            expert = expert_actions[step_index]
            predicted = predicted_actions[step_index]
            hud_y = header_h + image_h
            draw.text((14, hud_y + 9), "translation command (green: expert, red: model)", fill=TEXT_COLOR, font=small_font)
            centers = (112, 320, 528)
            for axis_index, (axis_name, center_x) in enumerate(zip(("dx", "dy", "dz"), centers)):
                draw.text((center_x - 10, hud_y + 32), axis_name, fill=TEXT_COLOR, font=small_font)
                draw_command_bar(draw, center_x, hud_y + 56, expert[axis_index], translation_scale, EXPERT_COLOR)
                draw_command_bar(draw, center_x, hud_y + 67, predicted[axis_index], translation_scale, MODEL_COLOR)

            draw.text(
                (14, hud_y + 81),
                f"gripper  expert {expert[6]:.2f} ({'OPEN' if expert[6] > 0.5 else 'CLOSED'})",
                fill=EXPERT_COLOR,
                font=small_font,
            )
            draw.text(
                (328, hud_y + 81),
                f"model {predicted[6]:.2f} ({'OPEN' if predicted[6] > 0.5 else 'CLOSED'})",
                fill=MODEL_COLOR,
                font=small_font,
            )

            timeline_x0, timeline_x1, timeline_y = 14, width - 14, hud_y + 119
            for timeline_step in range(count):
                x_start = timeline_x0 + int((timeline_x1 - timeline_x0) * timeline_step / count)
                x_end = timeline_x0 + int((timeline_x1 - timeline_x0) * (timeline_step + 1) / count)
                color = MODEL_COLOR if gripper_mismatch[timeline_step] else (95, 105, 115)
                draw.rectangle((x_start, timeline_y, max(x_start + 1, x_end), timeline_y + 9), fill=color)
            marker_x = timeline_x0 + int((timeline_x1 - timeline_x0) * step_index / max(1, count - 1))
            draw.line((marker_x, timeline_y - 5, marker_x, timeline_y + 14), fill=(255, 255, 255), width=2)
            draw.text((14, hud_y + 134), "red timeline = expert/model gripper-state mismatch", fill=(180, 185, 190), font=small_font)
            writer.append_data(np.asarray(canvas))


def move_inputs_to_cuda(inputs: object, torch_module: object) -> dict[str, object]:
    return {
        key: (
            value.to("cuda:0", dtype=torch_module.bfloat16)
            if torch_module.is_tensor(value) and torch_module.is_floating_point(value)
            else value.to("cuda:0")
            if torch_module.is_tensor(value)
            else value
        )
        for key, value in inputs.items()
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.openvla_repo.is_dir():
        raise FileNotFoundError(f"OpenVLA repository not found: {args.openvla_repo}")
    sys.path.insert(0, str(args.openvla_repo))

    required_checkpoint_files = (
        "config.json",
        "dataset_statistics.json",
        "model.safetensors.index.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
    )
    missing = [name for name in required_checkpoint_files if not (args.checkpoint / name).exists()]
    if missing:
        raise FileNotFoundError(f"Incomplete checkpoint {args.checkpoint}; missing: {', '.join(missing)}")

    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    import tensorflow_datasets as tfds
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the OpenVLA subprocess.")

    requested = sorted(set(args.episode_indices))
    if requested[0] < 0:
        raise ValueError("Episode indices must be non-negative.")

    print(f"Loading test split: {args.data_root / args.dataset_name}", flush=True)
    dataset = tfds.load(
        args.dataset_name,
        split="test",
        data_dir=str(args.data_root),
        shuffle_files=False,
    )

    print(f"Loading merged checkpoint: {args.checkpoint}", flush=True)
    processor = AutoProcessor.from_pretrained(str(args.checkpoint), trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        str(args.checkpoint),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to("cuda:0")

    with (args.checkpoint / "dataset_statistics.json").open("r", encoding="utf-8") as handle:
        dataset_statistics = json.load(handle)
    if args.dataset_name not in dataset_statistics:
        raise KeyError(f"Missing {args.dataset_name!r} in dataset_statistics.json")
    model.norm_stats = dataset_statistics
    model.config.norm_stats = dataset_statistics
    model.eval()

    summaries: list[dict[str, object]] = []
    found: set[int] = set()
    for episode_index, episode in enumerate(tfds.as_numpy(dataset)):
        if episode_index not in requested:
            if episode_index > requested[-1]:
                break
            continue

        found.add(episode_index)
        steps = list(episode["steps"])
        if args.max_steps is not None:
            steps = steps[: args.max_steps]
        if not steps:
            raise RuntimeError(f"Held-out episode {episode_index} contains no selected steps.")

        images = [Image.fromarray(step["observation"]["image"]).convert("RGB") for step in steps]
        expert_actions = np.stack([np.asarray(step["action"], dtype=np.float32) for step in steps])
        states = np.stack([np.asarray(step["observation"]["state"], dtype=np.float32) for step in steps])
        cube_xyz = np.stack([np.asarray(step["observation"]["cube_pose"][:3], dtype=np.float32) for step in steps])
        target_xyz = np.stack([np.asarray(step["observation"]["target_pose"][:3], dtype=np.float32) for step in steps])
        instruction = decode_instruction(steps[0]["language_instruction"])
        prompt = f"In: What action should the robot take to {instruction}?\nOut: "

        predictions: list[np.ndarray] = []
        started = time.time()
        for step_index, image in enumerate(images):
            inputs = move_inputs_to_cuda(processor(prompt, image), torch)
            with torch.inference_mode():
                action = model.predict_action(
                    **inputs,
                    unnorm_key=args.dataset_name,
                    do_sample=False,
                )
            prediction = np.asarray(action, dtype=np.float32).reshape(-1)
            if prediction.shape != expert_actions[step_index].shape:
                raise ValueError(
                    f"Step {step_index}: predicted shape {prediction.shape} does not match "
                    f"expert shape {expert_actions[step_index].shape}."
                )
            predictions.append(prediction)
            if step_index == 0 or (step_index + 1) % 10 == 0 or step_index + 1 == len(images):
                print(
                    f"episode {episode_index:03d}: predicted {step_index + 1}/{len(images)} frames",
                    flush=True,
                )

        predicted_actions = np.stack(predictions)
        bounds = phase_boundaries(expert_actions, cube_xyz)
        prefix = f"episode_{episode_index:03d}"
        path_plot = args.output_dir / f"{prefix}_path.png"
        rotation_plot = args.output_dir / f"{prefix}_rotations.png"
        contact_sheet = args.output_dir / f"{prefix}_contact_sheet.png"
        video = args.output_dir / f"{prefix}_overlay.mp4"
        predictions_file = args.output_dir / f"{prefix}_predictions.npz"

        save_path_plot(
            path_plot,
            episode_index,
            states,
            cube_xyz,
            target_xyz,
            expert_actions,
            predicted_actions,
            bounds,
        )
        rotation_metrics = save_rotation_plot(
            rotation_plot,
            episode_index,
            expert_actions,
            predicted_actions,
            bounds,
        )
        save_contact_sheet(contact_sheet, images, expert_actions, predicted_actions, bounds)
        save_video(video, episode_index, images, expert_actions, predicted_actions, bounds, args.fps)
        np.savez_compressed(
            predictions_file,
            expert_actions=expert_actions,
            predicted_actions=predicted_actions,
            states=states,
            cube_xyz=cube_xyz,
            target_xyz=target_xyz,
        )

        summary = {
            "episode_index": episode_index,
            "steps": len(steps),
            "instruction": instruction,
            "phase_boundaries": bounds,
            "elapsed_seconds": round(time.time() - started, 2),
            "path_plot": str(path_plot.resolve()),
            "rotation_plot": str(rotation_plot.resolve()),
            "rotation_metrics": rotation_metrics,
            "contact_sheet": str(contact_sheet.resolve()),
            "video": str(video.resolve()),
            "predictions": str(predictions_file.resolve()),
        }
        summaries.append(summary)
        print(f"Saved visual diagnostics for episode {episode_index:03d}", flush=True)

    missing_indices = sorted(set(requested) - found)
    if missing_indices:
        raise IndexError(f"Test episode indices do not exist: {missing_indices}")

    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "checkpoint": str(args.checkpoint.resolve()),
                "dataset": args.dataset_name,
                "split": "test",
                "camera": "observation.image (third-person)",
                "teacher_forced": True,
                "episodes": summaries,
            },
            handle,
            indent=2,
        )
    print(f"SUMMARY_JSON={summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
