#!/usr/bin/env python3
"""Register the D1 third-person-only dataset for OpenVLA20."""

from __future__ import annotations

import argparse
import py_compile
import re
import shutil
from pathlib import Path


DATASET_NAME = "panda_pickplace_sim"

CONFIG_BLOCK = '''
    # BEGIN PANDA_D1_SINGLE_VIEW_V20_CONFIG
    "panda_pickplace_sim": {
        "image_obs_keys": {"primary": "image", "secondary": None, "wrist": None},
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["EEF_state", None, "gripper_state"],
        "state_encoding": StateEncoding.POS_EULER,
        "action_encoding": ActionEncoding.EEF_POS,
    },
    # END PANDA_D1_SINGLE_VIEW_V20_CONFIG
'''

TRANSFORM_BLOCK = '''

# BEGIN PANDA_D1_SINGLE_VIEW_V20_TRANSFORM
def panda_pickplace_sim_dataset_transform(
    trajectory: Dict[str, Any]
) -> Dict[str, Any]:
    """Use one third-person image and one action for every D1 timestep."""
    action = trajectory["action"]
    state = trajectory["observation"]["state"]
    gripper = tf.clip_by_value(action[:, -1:], 0.0, 1.0)

    trajectory["action"] = tf.concat([action[:, :6], gripper], axis=1)
    trajectory["observation"]["EEF_state"] = state[:, :6]
    trajectory["observation"]["gripper_state"] = state[:, -1:]
    return trajectory
# END PANDA_D1_SINGLE_VIEW_V20_TRANSFORM
'''

MIXTURE_LINE = '    "panda_pickplace_sim": [("panda_pickplace_sim", 1.0)],\n'


def backup_once(path: Path) -> None:
    backup = path.with_name(path.name + ".pre_openvla20_d1_singleview_backup")
    if not backup.exists():
        shutil.copy2(path, backup)
        print("Backup:", backup)


def replace_first_matching(text: str, patterns: list[str], replacement: str) -> str | None:
    for pattern in patterns:
        compiled = re.compile(pattern, re.DOTALL)
        if compiled.search(text):
            return compiled.sub("\n" + replacement.lstrip("\n"), text, count=1)
    return None


def upsert_config(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    updated = replace_first_matching(
        text,
        [
            r"\n    # BEGIN PANDA_D1_SINGLE_VIEW_V20_CONFIG.*?"
            r"    # END PANDA_D1_SINGLE_VIEW_V20_CONFIG\n",
            r"\n    # BEGIN PANDA_PICKPLACE_MULTIVIEW_CONFIG.*?"
            r"    # END PANDA_PICKPLACE_MULTIVIEW_CONFIG\n",
            r'\n    "panda_pickplace_sim": \{.*?\n    \},\n',
        ],
        CONFIG_BLOCK,
    )
    if updated is None:
        anchor = "OXE_DATASET_CONFIGS = {\n"
        if anchor not in text:
            raise RuntimeError(f"Could not locate dataset config registry in {path}")
        updated = text.replace(anchor, anchor + CONFIG_BLOCK, 1)
    path.write_text(updated, encoding="utf-8")


def upsert_transform(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    updated = replace_first_matching(
        text,
        [
            r"\n# BEGIN PANDA_D1_SINGLE_VIEW_V20_TRANSFORM.*?"
            r"# END PANDA_D1_SINGLE_VIEW_V20_TRANSFORM\n",
            r"\n# BEGIN PANDA_PICKPLACE_MULTIVIEW_TRANSFORM.*?"
            r"# END PANDA_PICKPLACE_MULTIVIEW_TRANSFORM\n",
            r"\ndef panda_pickplace_sim_dataset_transform\(.*?"
            r"(?=\n\n# === Registry ===)",
        ],
        TRANSFORM_BLOCK,
    )
    if updated is None:
        anchor = "\n\n# === Registry ==="
        if anchor not in text:
            raise RuntimeError(f"Could not locate transform registry in {path}")
        updated = text.replace(anchor, TRANSFORM_BLOCK + anchor, 1)

    registry = '    "panda_pickplace_sim": panda_pickplace_sim_dataset_transform,\n'
    if registry not in updated:
        anchor = "OXE_STANDARDIZATION_TRANSFORMS = {\n"
        if anchor not in updated:
            raise RuntimeError(f"Could not locate transform mapping in {path}")
        updated = updated.replace(anchor, anchor + registry, 1)
    path.write_text(updated, encoding="utf-8")


def upsert_mixture(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    existing = re.compile(r'^    "panda_pickplace_sim": .*?\n', re.MULTILINE)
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
    if "# PANDA_PICKPLACE_TRAIN_ONLY_STATISTICS" not in text:
        old = '''        full_dataset = dl.DLataset.from_rlds(
            builder, split="all", shuffle=False, num_parallel_reads=num_parallel_reads
        ).traj_map(restructure, num_parallel_calls)
'''
        new = '''        # PANDA_PICKPLACE_TRAIN_ONLY_STATISTICS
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

    if "# PANDA_PICKPLACE_OFFICIAL_SPLITS" not in text:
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
            raise RuntimeError(f"Could not locate training split block in {path}")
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
    print("OPENVLA20_D1_SINGLE_VIEW_REGISTRATION_INSTALLED")


if __name__ == "__main__":
    main()
