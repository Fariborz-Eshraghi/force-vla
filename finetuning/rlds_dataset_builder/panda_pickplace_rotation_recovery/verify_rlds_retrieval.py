"""Verify that built TFRecords preserve the raw rotation/recovery dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds


DATASET_NAME = "panda_pickplace_rotation_recovery"


def decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def load_raw_rows(raw_episode_dir: str) -> list[dict]:
    path = Path(raw_episode_dir) / "steps.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def verify_split(data_dir: Path, split: str, max_episodes: int | None) -> dict:
    dataset = tfds.load(DATASET_NAME, split=split, data_dir=str(data_dir))
    episode_count = 0
    step_count = 0
    rotation_chunks = []
    mode_counts: dict[str, int] = {}

    for episode in tfds.as_numpy(dataset):
        if max_episodes is not None and episode_count >= max_episodes:
            break
        steps = list(episode["steps"])
        raw_dir = decode_text(episode["episode_metadata"]["raw_episode_dir"])
        raw_rows = load_raw_rows(raw_dir)
        assert len(steps) == len(raw_rows) > 0

        actions = np.asarray([step["action"] for step in steps], dtype=np.float32)
        raw_actions = np.asarray([row["action"] for row in raw_rows], dtype=np.float32)
        assert actions.shape == raw_actions.shape == (len(steps), 7)
        assert np.allclose(actions, raw_actions, atol=1e-7)
        assert bool(steps[0]["is_first"])
        assert bool(steps[-1]["is_last"])
        assert bool(steps[-1]["is_terminal"])
        assert steps[0]["observation"]["image"].shape == (480, 640, 3)
        assert steps[0]["observation"]["wrist_image"].shape == (256, 256, 3)
        assert np.isfinite(actions).all()

        mode = decode_text(episode["episode_metadata"]["trajectory_mode"])
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        rotation_chunks.append(actions[:, 3:6])
        episode_count += 1
        step_count += len(steps)

    assert episode_count > 0, f"No {split} episodes were retrieved"
    rotations = np.concatenate(rotation_chunks, axis=0)
    rotation_abs_max = np.max(np.abs(rotations), axis=0)
    assert np.all(rotation_abs_max > 1e-4), (
        f"{split} has a zero rotation axis: {rotation_abs_max.tolist()}"
    )
    return {
        "split": split,
        "episodes_checked": episode_count,
        "steps_checked": step_count,
        "mode_counts": mode_counts,
        "rotation_abs_max_rad": rotation_abs_max.astype(float).tolist(),
        "rotation_nonzero_fraction": np.mean(
            np.abs(rotations) > 1e-5, axis=0
        ).astype(float).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    builder = tfds.builder(DATASET_NAME, data_dir=str(args.data_dir))
    print("Dataset:", builder.info.full_name)
    print("Splits:", builder.info.splits)
    results = [
        verify_split(args.data_dir, split, args.max_episodes)
        for split in ("train", "test")
    ]
    print(json.dumps(results, indent=2))
    print("ROTATION_RECOVERY_RLDS_VERIFIED")


if __name__ == "__main__":
    main()

