#!/usr/bin/env python3
"""Register single-view Panda rotation/recovery data in a local OpenVLA checkout."""

from __future__ import annotations

import argparse
import py_compile
import re
import shutil
from pathlib import Path


DATASET_NAME = "panda_pickplace_rotation_recovery"

CONFIG_BLOCK = '''
    # BEGIN PANDA_ROTATION_RECOVERY_CONFIG
    "panda_pickplace_rotation_recovery": {
        # The transform interleaves third-person and wrist images into one
        # primary stream while repeating the synchronized action label.
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": None},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["EEF_state", None, "gripper_state"],
        "state_encoding": StateEncoding.POS_EULER,
        "action_encoding": ActionEncoding.EEF_POS,
    },
    # END PANDA_ROTATION_RECOVERY_CONFIG
'''

TRANSFORM_BLOCK = '''

# BEGIN PANDA_ROTATION_RECOVERY_TRANSFORM
def panda_pickplace_rotation_recovery_dataset_transform(
    trajectory: Dict[str, Any]
) -> Dict[str, Any]:
    """Use only the fixed third-person observation."""
    action = trajectory["action"]
    gripper = tf.clip_by_value(action[:, -1:], 0.0, 1.0)
    state = trajectory["observation"]["state"]

    trajectory["action"] = tf.concat(
        [action[:, :6], gripper], axis=1
    )
    trajectory["observation"]["EEF_state"] = state[:, :6]
    trajectory["observation"]["gripper_state"] = state[:, -1:]
    return trajectory
# END PANDA_ROTATION_RECOVERY_TRANSFORM
'''

MIXTURE_LINE = (
    '    "panda_pickplace_rotation_recovery": '
    '[("panda_pickplace_rotation_recovery", 1.0)],\n'
)


def backup_once(path: Path) -> None:
    backup = path.with_name(path.name + ".pre_rotation_recovery_backup")
    if not backup.exists():
        shutil.copy2(path, backup)
        print("Backup:", backup)


def upsert_marked_block(
    path: Path,
    begin: str,
    end: str,
    block: str,
    anchor: str,
) -> None:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"\n[ \t]*{re.escape(begin)}.*?{re.escape(end)}\n",
        re.DOTALL,
    )
    if pattern.search(text):
        text = pattern.sub("\n" + block.lstrip("\n"), text, count=1)
    else:
        if anchor not in text:
            raise RuntimeError(f"Could not locate anchor {anchor!r} in {path}")
        text = text.replace(anchor, anchor + block, 1)
    path.write_text(text, encoding="utf-8")


def upsert_config(path: Path) -> None:
    upsert_marked_block(
        path,
        "# BEGIN PANDA_ROTATION_RECOVERY_CONFIG",
        "# END PANDA_ROTATION_RECOVERY_CONFIG",
        CONFIG_BLOCK,
        "OXE_DATASET_CONFIGS = {\n",
    )


def upsert_transform(path: Path) -> None:
    upsert_marked_block(
        path,
        "# BEGIN PANDA_ROTATION_RECOVERY_TRANSFORM",
        "# END PANDA_ROTATION_RECOVERY_TRANSFORM",
        TRANSFORM_BLOCK,
        "\n\n# === Registry ===",
    )
    text = path.read_text(encoding="utf-8")
    registry = (
        '    "panda_pickplace_rotation_recovery": '
        "panda_pickplace_rotation_recovery_dataset_transform,\n"
    )
    if registry not in text:
        anchor = "OXE_STANDARDIZATION_TRANSFORMS = {\n"
        if anchor not in text:
            raise RuntimeError(f"Could not locate transform registry in {path}")
        text = text.replace(anchor, anchor + registry, 1)
    path.write_text(text, encoding="utf-8")


def upsert_mixture(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    existing = re.compile(
        r'^    "panda_pickplace_rotation_recovery": .*?\n', re.MULTILINE
    )
    if existing.search(text):
        text = existing.sub(MIXTURE_LINE, text, count=1)
    else:
        anchor = "OXE_NAMED_MIXTURES: Dict[str, List[Tuple[str, float]]] = {\n"
        if anchor not in text:
            raise RuntimeError(f"Could not locate mixture registry in {path}")
        text = text.replace(anchor, anchor + MIXTURE_LINE, 1)
    path.write_text(text, encoding="utf-8")


def patch_official_splits(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    names = '{"panda_pickplace_sim", "panda_pickplace_rotation_recovery"}'

    # Support a checkout already patched for the earlier Panda dataset.
    text = text.replace(
        'name == "panda_pickplace_sim" and "train" in builder.info.splits',
        f'name in {names} and "train" in builder.info.splits',
    )
    text = text.replace(
        'name == "panda_pickplace_sim" and "test" in builder.info.splits',
        f'name in {names} and "test" in builder.info.splits',
    )

    if "# PANDA_PICKPLACE_TRAIN_ONLY_STATISTICS" not in text:
        old = '''        full_dataset = dl.DLataset.from_rlds(
            builder, split="all", shuffle=False, num_parallel_reads=num_parallel_reads
        ).traj_map(restructure, num_parallel_calls)
'''
        new = f'''        # PANDA_PICKPLACE_TRAIN_ONLY_STATISTICS
        statistics_split = (
            "train"
            if name in {names} and "train" in builder.info.splits
            else "all"
        )
        full_dataset = dl.DLataset.from_rlds(
            builder, split=statistics_split, shuffle=False, num_parallel_reads=num_parallel_reads
        ).traj_map(restructure, num_parallel_calls)
'''
        if old not in text:
            raise RuntimeError(f"Could not locate statistics block in {path}")
        text = text.replace(old, new, 1)

    if "# PANDA_PICKPLACE_OFFICIAL_SPLITS" not in text:
        old = '''    if "val" not in builder.info.splits:
        split = "train[:95%]" if train else "train[95%:]"
    else:
        split = "train" if train else "val"
'''
        new = f'''    # PANDA_PICKPLACE_OFFICIAL_SPLITS
    if name in {names} and "test" in builder.info.splits:
        split = "train" if train else "test"
    elif "val" not in builder.info.splits:
        split = "train[:95%]" if train else "train[95%:]"
    else:
        split = "train" if train else "val"
'''
        if old not in text:
            raise RuntimeError(f"Could not locate train/validation block in {path}")
        text = text.replace(old, new, 1)

    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args()

    root = args.repo.expanduser().resolve()
    oxe = root / "prismatic/vla/datasets/rlds/oxe"
    paths = {
        "config": oxe / "configs.py",
        "transform": oxe / "transforms.py",
        "mixture": oxe / "mixtures.py",
        "dataset": root / "prismatic/vla/datasets/rlds/dataset.py",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
        backup_once(path)

    upsert_config(paths["config"])
    upsert_transform(paths["transform"])
    upsert_mixture(paths["mixture"])
    patch_official_splits(paths["dataset"])

    for path in paths.values():
        py_compile.compile(str(path), doraise=True)
        print("Patched and compiled:", path)

    print("ROTATION_RECOVERY_SINGLE_VIEW_REGISTRATION_INSTALLED")


if __name__ == "__main__":
    main()

