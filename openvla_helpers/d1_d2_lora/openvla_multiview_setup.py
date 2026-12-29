#!/usr/bin/env python3
"""Register paired third-person/wrist training for panda_pickplace_sim."""

from __future__ import annotations

import argparse
import py_compile
import re
import shutil
from pathlib import Path


DATASET_NAME = "panda_pickplace_sim"

CONFIG_BLOCK = '''
    # BEGIN PANDA_PICKPLACE_MULTIVIEW_CONFIG
    "panda_pickplace_sim": {
        # The standardization transform interleaves third-person and wrist
        # images into this one primary stream before OpenVLA samples frames.
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": None},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["EEF_state", None, "gripper_state"],
        "state_encoding": StateEncoding.POS_EULER,
        "action_encoding": ActionEncoding.EEF_POS,
    },
    # END PANDA_PICKPLACE_MULTIVIEW_CONFIG
'''

TRANSFORM_BLOCK = '''

# BEGIN PANDA_PICKPLACE_MULTIVIEW_TRANSFORM
def panda_pickplace_sim_dataset_transform(trajectory: Dict[str, Any]) -> Dict[str, Any]:
    """Interleave third-person and wrist views with the same action label."""
    third_person = trajectory["observation"]["image"]
    wrist = trajectory["observation"]["wrist_image"]

    if third_person.dtype == tf.string:
        # dlimp keeps JPEGs encoded at this stage, so differently sized camera
        # frames can be interleaved directly and decoded/resized afterward.
        paired_images = tf.reshape(tf.stack([third_person, wrist], axis=1), [-1])
    else:
        # Direct TFDS iteration may already decode the images. Give those
        # tensors a common shape before stacking (used by Cell J verification).
        wrist = tf.image.resize(
            wrist,
            tf.shape(third_person)[1:3],
            method="bilinear",
            antialias=True,
        )
        wrist = tf.cast(tf.clip_by_value(tf.round(wrist), 0.0, 255.0), third_person.dtype)
        paired_images = tf.stack([third_person, wrist], axis=1)
        paired_images = tf.reshape(
            paired_images,
            tf.concat([[-1], tf.shape(third_person)[1:]], axis=0),
        )
        paired_images.set_shape(tf.TensorShape([None]).concatenate(third_person.shape[1:]))

    # Original order t0, t1, ... becomes:
    #   third_t0, wrist_t0, third_t1, wrist_t1, ...
    # Every paired sample therefore keeps exactly the same action and language.
    gripper_action = tf.clip_by_value(trajectory["action"][:, -1:], 0.0, 1.0)
    action = tf.concat([trajectory["action"][:, :6], gripper_action], axis=1)
    state = trajectory["observation"]["state"]

    trajectory["action"] = tf.repeat(action, repeats=2, axis=0)
    trajectory["language_instruction"] = tf.repeat(
        trajectory["language_instruction"], repeats=2, axis=0
    )
    trajectory["observation"]["image"] = paired_images
    trajectory["observation"]["EEF_state"] = tf.repeat(state[:, :6], repeats=2, axis=0)
    trajectory["observation"]["gripper_state"] = tf.repeat(state[:, -1:], repeats=2, axis=0)
    return trajectory
# END PANDA_PICKPLACE_MULTIVIEW_TRANSFORM
'''

MIXTURE_LINE = '    "panda_pickplace_sim": [("panda_pickplace_sim", 1.0)],\n'


def backup_once(path: Path) -> None:
    backup = path.with_name(path.name + ".pre_multiview_backup")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"Backup: {backup}")


def upsert_config(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    marker_pattern = re.compile(
        r"\n    # BEGIN PANDA_PICKPLACE_MULTIVIEW_CONFIG.*?"
        r"    # END PANDA_PICKPLACE_MULTIVIEW_CONFIG\n",
        re.DOTALL,
    )
    legacy_pattern = re.compile(
        r'\n    "panda_pickplace_sim": \{.*?\n    \},\n',
        re.DOTALL,
    )
    if marker_pattern.search(text):
        text = marker_pattern.sub("\n" + CONFIG_BLOCK.lstrip("\n"), text, count=1)
    elif legacy_pattern.search(text):
        text = legacy_pattern.sub("\n" + CONFIG_BLOCK.lstrip("\n"), text, count=1)
    else:
        anchor = "OXE_DATASET_CONFIGS = {\n"
        if anchor not in text:
            raise RuntimeError(f"Could not locate OXE_DATASET_CONFIGS in {path}")
        text = text.replace(anchor, anchor + CONFIG_BLOCK, 1)
    path.write_text(text, encoding="utf-8")


def upsert_transform(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    marker_pattern = re.compile(
        r"\n# BEGIN PANDA_PICKPLACE_MULTIVIEW_TRANSFORM.*?"
        r"# END PANDA_PICKPLACE_MULTIVIEW_TRANSFORM\n",
        re.DOTALL,
    )
    legacy_pattern = re.compile(
        r"\ndef panda_pickplace_sim_dataset_transform\(.*?"
        r"(?=\n\n# === Registry ===)",
        re.DOTALL,
    )
    if marker_pattern.search(text):
        text = marker_pattern.sub(TRANSFORM_BLOCK, text, count=1)
    elif legacy_pattern.search(text):
        text = legacy_pattern.sub(TRANSFORM_BLOCK.rstrip("\n"), text, count=1)
    else:
        anchor = "\n\n# === Registry ==="
        if anchor not in text:
            raise RuntimeError(f"Could not locate transform registry in {path}")
        text = text.replace(anchor, TRANSFORM_BLOCK + anchor, 1)

    registry = '    "panda_pickplace_sim": panda_pickplace_sim_dataset_transform,\n'
    if registry not in text:
        anchor = "OXE_STANDARDIZATION_TRANSFORMS = {\n"
        if anchor not in text:
            raise RuntimeError(f"Could not locate OXE_STANDARDIZATION_TRANSFORMS in {path}")
        text = text.replace(anchor, anchor + registry, 1)
    path.write_text(text, encoding="utf-8")


def upsert_mixture(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    existing = re.compile(r'^    "panda_pickplace_sim": .*?\n', re.MULTILINE)
    if existing.search(text):
        text = existing.sub(MIXTURE_LINE, text, count=1)
    else:
        anchor = "OXE_NAMED_MIXTURES: Dict[str, List[Tuple[str, float]]] = {\n"
        if anchor not in text:
            raise RuntimeError(f"Could not locate OXE_NAMED_MIXTURES in {path}")
        text = text.replace(anchor, anchor + MIXTURE_LINE, 1)
    path.write_text(text, encoding="utf-8")


def patch_train_test_boundaries(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    stats_marker = "# PANDA_PICKPLACE_TRAIN_ONLY_STATISTICS"
    if stats_marker not in text:
        old = '''        full_dataset = dl.DLataset.from_rlds(
            builder, split="all", shuffle=False, num_parallel_reads=num_parallel_reads
        ).traj_map(restructure, num_parallel_calls)
'''
        new = '''        # PANDA_PICKPLACE_TRAIN_ONLY_STATISTICS
        # Keep the official test split out of action normalization statistics.
        statistics_split = (
            "train"
            if name == "panda_pickplace_sim" and "train" in builder.info.splits
            else "all"
        )
        full_dataset = dl.DLataset.from_rlds(
            builder, split=statistics_split, shuffle=False, num_parallel_reads=num_parallel_reads
        ).traj_map(restructure, num_parallel_calls)
'''
        if old not in text:
            raise RuntimeError(f"Could not locate statistics split block in {path}")
        text = text.replace(old, new, 1)

    split_marker = "# PANDA_PICKPLACE_OFFICIAL_SPLITS"
    if split_marker not in text:
        old = '''    if "val" not in builder.info.splits:
        split = "train[:95%]" if train else "train[95%:]"
    else:
        split = "train" if train else "val"
'''
        new = '''    # PANDA_PICKPLACE_OFFICIAL_SPLITS
    if name == "panda_pickplace_sim" and "test" in builder.info.splits:
        split = "train" if train else "test"
    elif "val" not in builder.info.splits:
        split = "train[:95%]" if train else "train[95%:]"
    else:
        split = "train" if train else "val"
'''
        if old not in text:
            raise RuntimeError(f"Could not locate train/validation split block in {path}")
        text = text.replace(old, new, 1)

    path.write_text(text, encoding="utf-8")


def patch_distributed_cleanup(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    marker = "# PANDA_PICKPLACE_DESTROY_PROCESS_GROUP"
    if marker in text:
        return
    anchor = '''

if __name__ == "__main__":
    finetune()
'''
    replacement = '''

    # PANDA_PICKPLACE_DESTROY_PROCESS_GROUP
    # torchrun initializes a process group even for one GPU; close it cleanly.
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    finetune()
'''
    if anchor not in text:
        raise RuntimeError(f"Could not locate finetune entrypoint in {path}")
    path.write_text(text.replace(anchor, replacement, 1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()

    root = args.repo.resolve()
    oxe = root / "prismatic/vla/datasets/rlds/oxe"
    paths = {
        "config": oxe / "configs.py",
        "transform": oxe / "transforms.py",
        "mixture": oxe / "mixtures.py",
        "dataset": root / "prismatic/vla/datasets/rlds/dataset.py",
        "finetune": root / "vla-scripts/finetune.py",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
        backup_once(path)

    upsert_config(paths["config"])
    upsert_transform(paths["transform"])
    upsert_mixture(paths["mixture"])
    patch_train_test_boundaries(paths["dataset"])
    patch_distributed_cleanup(paths["finetune"])

    for path in paths.values():
        py_compile.compile(str(path), doraise=True)
        print(f"Patched and compiled: {path}")


if __name__ == "__main__":
    main()
