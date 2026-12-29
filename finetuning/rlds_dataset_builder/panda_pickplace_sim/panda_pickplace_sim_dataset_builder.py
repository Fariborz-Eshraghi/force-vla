"""RLDS/TFDS builder for MuJoCo Panda pick-place OpenVLA LoRA data."""

from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image


DEFAULT_RAW_DATA_DIR = Path(
    r"D:\Origins\Polimi\Thesis\Codes\OpenVLA_LoRA_Data\panda_pickplace_commanded_gripper_contact_20260707_181514"
)


def _as_float32(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _quat_wxyz_to_rpy(quat_wxyz: Any) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to roll/pitch/yaw radians."""
    w, x, y, z = [float(v) for v in quat_wxyz]

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return np.asarray([roll, pitch, yaw], dtype=np.float32)


class PandaPickplaceSim(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for MuJoCo Panda pick-place simulation demonstrations."""

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {"1.0.0": "Initial two-camera Panda pick-place simulation RLDS conversion."}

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
                                        doc="Third-person RGB observation.",
                                    ),
                                    "wrist_image": tfds.features.Image(
                                        shape=(256, 256, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                        doc="Agentic/wrist RGB observation.",
                                    ),
                                    "state": tfds.features.Tensor(
                                        shape=(7,),
                                        dtype=np.float32,
                                        doc=(
                                            "End-effector state: "
                                            "[x, y, z, roll, pitch, yaw, measured_gripper_open_fraction]."
                                        ),
                                    ),
                                    "joint_qpos": tfds.features.Tensor(
                                        shape=(7,),
                                        dtype=np.float32,
                                        doc="Panda arm joint positions.",
                                    ),
                                    "gripper_qpos": tfds.features.Tensor(
                                        shape=(2,),
                                        dtype=np.float32,
                                        doc="Measured Panda finger joint positions.",
                                    ),
                                    "cube_pose": tfds.features.Tensor(
                                        shape=(7,),
                                        dtype=np.float32,
                                        doc="Cube pose [x, y, z, qw, qx, qy, qz].",
                                    ),
                                    "target_pose": tfds.features.Tensor(
                                        shape=(7,),
                                        dtype=np.float32,
                                        doc="Target pose [x, y, z, qw, qx, qy, qz].",
                                    ),
                                }
                            ),
                            "action": tfds.features.Tensor(
                                shape=(7,),
                                dtype=np.float32,
                                doc=(
                                    "OpenVLA action: "
                                    "[dx, dy, dz, droll, dpitch, dyaw, commanded_gripper_open_fraction]."
                                ),
                            ),
                            "discount": tfds.features.Scalar(dtype=np.float32),
                            "reward": tfds.features.Scalar(dtype=np.float32),
                            "is_first": tfds.features.Scalar(dtype=np.bool_),
                            "is_last": tfds.features.Scalar(dtype=np.bool_),
                            "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                            "language_instruction": tfds.features.Text(),
                            # OpenVLA uses language_instruction directly. We keep this field for compatibility
                            # with the official RLDS builder example, but avoid the heavy TF-Hub USE dependency.
                            "language_embedding": tfds.features.Tensor(shape=(512,), dtype=np.float32),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict(
                        {
                            "file_path": tfds.features.Text(),
                            "raw_episode_dir": tfds.features.Text(),
                            "episode_id": tfds.features.Scalar(dtype=np.int64),
                            "success": tfds.features.Scalar(dtype=np.bool_),
                            "random_seed": tfds.features.Scalar(dtype=np.int64),
                        }
                    ),
                }
            )
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        raw_dir = Path(os.environ.get("PANDA_PICKPLACE_RAW_DIR", str(DEFAULT_RAW_DATA_DIR))).expanduser()
        if not raw_dir.exists():
            raise FileNotFoundError(
                f"Raw data folder not found: {raw_dir}. "
                "Set PANDA_PICKPLACE_RAW_DIR to your OpenVLA08 data run folder."
            )
        return {
            "train": self._generate_examples(raw_dir / "train"),
            "test": self._generate_examples(raw_dir / "test"),
        }

    def _generate_examples(self, split_dir: Path) -> Iterator[Tuple[str, Dict[str, Any]]]:
        steps_paths = sorted(glob.glob(str(split_dir / "episode_*" / "steps.jsonl")))
        for steps_path_str in steps_paths:
            steps_path = Path(steps_path_str)
            episode_dir = steps_path.parent
            metadata_path = episode_dir / "episode_metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

            rows = [
                json.loads(line)
                for line in steps_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not rows:
                continue

            episode = []
            for i, row in enumerate(rows):
                agentic_path = episode_dir / row["image_before_action"]["agentic"]
                third_person_path = episode_dir / row["image_before_action"]["third_person"]

                ee_position = _as_float32(row["end_effector_pose"]["position"])
                ee_rpy = _quat_wxyz_to_rpy(row["end_effector_pose"]["quat_wxyz"])
                measured_gripper = np.asarray(
                    [float(row.get("measured_gripper_open_fraction", 0.0))],
                    dtype=np.float32,
                )
                state = np.concatenate([ee_position, ee_rpy, measured_gripper], axis=0).astype(np.float32)

                joint_qpos = _as_float32([row["joint_qpos"][f"joint{j}"] for j in range(1, 8)])
                gripper_qpos = _as_float32(
                    [row["gripper_qpos"]["finger_joint1"], row["gripper_qpos"]["finger_joint2"]]
                )
                cube_pose = _as_float32(
                    row["cube_pose"]["position"] + row["cube_pose"]["quat_wxyz"]
                )
                target_pose = _as_float32(
                    row["target_corner_pose"]["position"] + row["target_corner_pose"]["quat_wxyz"]
                )

                is_last = i == (len(rows) - 1)
                episode.append(
                    {
                        "observation": {
                            "image": _load_rgb(third_person_path),
                            "wrist_image": _load_rgb(agentic_path),
                            "state": state,
                            "joint_qpos": joint_qpos,
                            "gripper_qpos": gripper_qpos,
                            "cube_pose": cube_pose,
                            "target_pose": target_pose,
                        },
                        "action": _as_float32(row["action"]),
                        "discount": np.float32(1.0),
                        "reward": np.float32(1.0 if is_last and bool(row.get("success", False)) else 0.0),
                        "is_first": i == 0,
                        "is_last": is_last,
                        "is_terminal": is_last,
                        "language_instruction": row["language_instruction"],
                        "language_embedding": np.zeros((512,), dtype=np.float32),
                    }
                )

            sample = {
                "steps": episode,
                "episode_metadata": {
                    "file_path": str(steps_path),
                    "raw_episode_dir": str(episode_dir),
                    "episode_id": int(metadata.get("episode_id", rows[0].get("episode_id", -1))),
                    "success": bool(metadata.get("success", rows[-1].get("success", False))),
                    "random_seed": int(metadata.get("seed", rows[0].get("random_seed", -1))),
                },
            }
            sample_id = f"{split_dir.name}_{episode_dir.name}"
            yield sample_id, sample
