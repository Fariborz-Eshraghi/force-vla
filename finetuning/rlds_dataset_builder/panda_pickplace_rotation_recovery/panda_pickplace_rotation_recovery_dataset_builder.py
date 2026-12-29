"""RLDS/TFDS builder for pose-aware Panda pick-place demonstrations."""

from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import numpy as np
import tensorflow_datasets as tfds
from PIL import Image


RAW_DIR_ENV = "PANDA_ROTATION_RECOVERY_RAW_DIR"


def _as_float32(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _quat_wxyz_to_rpy(quat_wxyz: Any) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to XYZ roll/pitch/yaw radians."""
    w, x, y, z = [float(v) for v in quat_wxyz]
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sin_pitch = float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    pitch = math.asin(sin_pitch)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.asarray([roll, pitch, yaw], dtype=np.float32)


class PandaPickplaceRotationRecovery(tfds.core.GeneratorBasedBuilder):
    """Pose-aware pick-place data with paired cameras and recovery states."""

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {
        "1.0.0": (
            "Initial 10 Hz paired-view dataset with measured XYZ/rotation deltas, "
            "pose-aware expert control, and mid-task recovery trajectories."
        )
    }

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    "image": tfds.features.Image(
                                        shape=(480, 640, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                        doc="Fixed third-person RGB observation.",
                                    ),
                                    "wrist_image": tfds.features.Image(
                                        shape=(256, 256, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                        doc="Wrist/agentic RGB observation at the same timestamp.",
                                    ),
                                    "state": tfds.features.Tensor(
                                        shape=(7,),
                                        dtype=np.float32,
                                        doc=(
                                            "End-effector state [x, y, z, roll, pitch, yaw, "
                                            "measured_gripper_open_fraction]."
                                        ),
                                    ),
                                    "joint_qpos": tfds.features.Tensor(
                                        shape=(7,), dtype=np.float32
                                    ),
                                    "gripper_qpos": tfds.features.Tensor(
                                        shape=(2,), dtype=np.float32
                                    ),
                                    "cube_pose": tfds.features.Tensor(
                                        shape=(7,), dtype=np.float32
                                    ),
                                    "target_pose": tfds.features.Tensor(
                                        shape=(7,), dtype=np.float32
                                    ),
                                }
                            ),
                            "action": tfds.features.Tensor(
                                shape=(7,),
                                dtype=np.float32,
                                doc=(
                                    "Action [dx, dy, dz, droll, dpitch, dyaw, gripper]. "
                                    "Rotation is a world-frame incremental rotation vector in radians."
                                ),
                            ),
                            "discount": tfds.features.Scalar(dtype=np.float32),
                            "reward": tfds.features.Scalar(dtype=np.float32),
                            "is_first": tfds.features.Scalar(dtype=np.bool_),
                            "is_last": tfds.features.Scalar(dtype=np.bool_),
                            "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                            "language_instruction": tfds.features.Text(),
                            "language_embedding": tfds.features.Tensor(
                                shape=(512,), dtype=np.float32
                            ),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict(
                        {
                            "file_path": tfds.features.Text(),
                            "raw_episode_dir": tfds.features.Text(),
                            "episode_id": tfds.features.Scalar(dtype=np.int64),
                            "success": tfds.features.Scalar(dtype=np.bool_),
                            "random_seed": tfds.features.Scalar(dtype=np.int64),
                            "trajectory_mode": tfds.features.Text(),
                            "recovery_phase": tfds.features.Text(),
                        }
                    ),
                }
            )
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        raw_value = os.environ.get(RAW_DIR_ENV, "").strip()
        if not raw_value:
            raise RuntimeError(
                f"Set {RAW_DIR_ENV} to the completed raw dataset run directory."
            )
        raw_dir = Path(raw_value).expanduser().resolve()
        if not raw_dir.is_dir():
            raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")
        for split in ("train", "test"):
            if not (raw_dir / split).is_dir():
                raise FileNotFoundError(f"Missing raw split: {raw_dir / split}")
        return {
            "train": self._generate_examples(raw_dir / "train"),
            "test": self._generate_examples(raw_dir / "test"),
        }

    def _generate_examples(self, split_dir: Path) -> Iterator[Tuple[str, Dict[str, Any]]]:
        steps_paths = sorted(glob.glob(str(split_dir / "episode_*" / "steps.jsonl")))
        if not steps_paths:
            raise RuntimeError(f"No episodes found in {split_dir}")

        for steps_path_str in steps_paths:
            steps_path = Path(steps_path_str)
            episode_dir = steps_path.parent
            metadata_path = episode_dir / "episode_metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            rows = [
                json.loads(line)
                for line in steps_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not rows:
                continue

            episode = []
            for index, row in enumerate(rows):
                wrist_path = episode_dir / row["image_before_action"]["agentic"]
                third_path = episode_dir / row["image_before_action"]["third_person"]
                ee_position = _as_float32(row["end_effector_pose"]["position"])
                ee_rpy = _quat_wxyz_to_rpy(row["end_effector_pose"]["quat_wxyz"])
                measured_gripper = np.asarray(
                    [float(row.get("measured_gripper_open_fraction", 0.0))],
                    dtype=np.float32,
                )
                state = np.concatenate(
                    [ee_position, ee_rpy, measured_gripper], axis=0
                ).astype(np.float32)
                joint_qpos = _as_float32(
                    [row["joint_qpos"][f"joint{joint}"] for joint in range(1, 8)]
                )
                gripper_qpos = _as_float32(
                    [
                        row["gripper_qpos"]["finger_joint1"],
                        row["gripper_qpos"]["finger_joint2"],
                    ]
                )
                cube_pose = _as_float32(
                    row["cube_pose"]["position"] + row["cube_pose"]["quat_wxyz"]
                )
                target_pose = _as_float32(
                    row["target_corner_pose"]["position"]
                    + row["target_corner_pose"]["quat_wxyz"]
                )
                is_last = index == len(rows) - 1
                episode.append(
                    {
                        "observation": {
                            "image": _load_rgb(third_path),
                            "wrist_image": _load_rgb(wrist_path),
                            "state": state,
                            "joint_qpos": joint_qpos,
                            "gripper_qpos": gripper_qpos,
                            "cube_pose": cube_pose,
                            "target_pose": target_pose,
                        },
                        "action": _as_float32(row["action"]),
                        "discount": np.float32(1.0),
                        "reward": np.float32(
                            1.0 if is_last and bool(row.get("success", False)) else 0.0
                        ),
                        "is_first": index == 0,
                        "is_last": is_last,
                        "is_terminal": is_last,
                        "language_instruction": row["language_instruction"],
                        "language_embedding": np.zeros((512,), dtype=np.float32),
                    }
                )

            recovery = metadata.get("recovery") or {}
            yield f"{split_dir.name}_{episode_dir.name}", {
                "steps": episode,
                "episode_metadata": {
                    "file_path": str(steps_path),
                    "raw_episode_dir": str(episode_dir),
                    "episode_id": int(metadata["episode_id"]),
                    "success": bool(metadata["success"]),
                    "random_seed": int(metadata["seed"]),
                    "trajectory_mode": str(metadata["trajectory_mode"]),
                    "recovery_phase": str(recovery.get("phase", "none")),
                },
            }

