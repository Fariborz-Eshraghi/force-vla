#!/usr/bin/env python3
"""Register Panda D4 joint-proprio data in an OpenVLA-OFT checkout."""

from __future__ import annotations

import argparse
import py_compile
import re
import shutil
from pathlib import Path


DATASET_NAME = "panda_pickplace_d4"

CONFIG_BLOCK = '''
    # BEGIN PANDA_D4_CONFIG
    "panda_pickplace_d4": {
        "image_obs_keys": {
            "primary": "image",
            "secondary": None,
            "wrist": "wrist_image",
        },
        "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
        "state_obs_keys": ["joint_qpos", "gripper_open_fraction"],
        "state_encoding": StateEncoding.JOINT,
        "action_encoding": ActionEncoding.EEF_POS,
    },
    # END PANDA_D4_CONFIG
'''

TRANSFORM_BLOCK = '''

# BEGIN PANDA_D4_TRANSFORM
def panda_pickplace_d4_dataset_transform(
    trajectory: Dict[str, Any]
) -> Dict[str, Any]:
    """Keep the 7D Cartesian action and measured 8D joint proprioception."""
    action = tf.cast(trajectory["action"], tf.float32)
    trajectory["action"] = tf.concat(
        [action[:, :6], tf.clip_by_value(action[:, -1:], 0.0, 1.0)],
        axis=1,
    )
    return trajectory
# END PANDA_D4_TRANSFORM
'''

CONSTANTS_BLOCK = '''

# BEGIN PANDA_D4_CONSTANTS
PANDA_D4_CONSTANTS = {
    "NUM_ACTIONS_CHUNK": 8,
    "ACTION_DIM": 7,
    "PROPRIO_DIM": 8,
    "ACTION_PROPRIO_NORMALIZATION_TYPE": NormalizationType.BOUNDS_Q99,
}
# END PANDA_D4_CONSTANTS
'''

MIXTURE_LINE = '    "panda_pickplace_d4": [("panda_pickplace_d4", 1.0)],\n'


def backup_once(path: Path) -> None:
    backup = path.with_name(path.name + ".pre_panda_d4_backup")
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


def patch_config(path: Path) -> None:
    upsert_marked_block(
        path,
        "# BEGIN PANDA_D4_CONFIG",
        "# END PANDA_D4_CONFIG",
        CONFIG_BLOCK,
        "OXE_DATASET_CONFIGS = {\n",
    )


def patch_transform(path: Path) -> None:
    upsert_marked_block(
        path,
        "# BEGIN PANDA_D4_TRANSFORM",
        "# END PANDA_D4_TRANSFORM",
        TRANSFORM_BLOCK,
        "\n\n# === Registry ===",
    )
    text = path.read_text(encoding="utf-8")
    registry = (
        '    "panda_pickplace_d4": '
        "panda_pickplace_d4_dataset_transform,\n"
    )
    if registry not in text:
        anchor = "OXE_STANDARDIZATION_TRANSFORMS = {\n"
        if anchor not in text:
            raise RuntimeError(f"Could not locate transform registry in {path}")
        text = text.replace(anchor, anchor + registry, 1)
    path.write_text(text, encoding="utf-8")


def patch_mixture(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    existing = re.compile(
        r'^    "panda_pickplace_d4": .*?\n', re.MULTILINE
    )
    if existing.search(text):
        text = existing.sub(MIXTURE_LINE, text, count=1)
    else:
        anchor = "OXE_NAMED_MIXTURES: Dict[str, List[Tuple[str, float]]] = {\n"
        if anchor not in text:
            raise RuntimeError(f"Could not locate mixture registry in {path}")
        text = text.replace(anchor, anchor + MIXTURE_LINE, 1)
    path.write_text(text, encoding="utf-8")


def patch_constants(path: Path) -> None:
    upsert_marked_block(
        path,
        "# BEGIN PANDA_D4_CONSTANTS",
        "# END PANDA_D4_CONSTANTS",
        CONSTANTS_BLOCK,
        "\n\n# Function to detect robot platform from command line arguments",
    )
    text = path.read_text(encoding="utf-8")
    if "# PANDA_D4_PLATFORM_DETECTION" not in text:
        # A sibling Panda dataset's setup script (e.g. D3) may already have
        # claimed the "if" slot in this elif-chain, demoting this "libero"
        # check to "elif" -- match whichever keyword is actually there
        # instead of assuming this is a pristine, LIBERO-first file.
        pattern = re.compile(
            r'    (if|elif) "libero" in cmd_args:\n'
            r'        return "LIBERO"\n'
            r'    elif "aloha" in cmd_args:\n'
        )
        match = pattern.search(text)
        if match is None:
            raise RuntimeError(f"Could not patch platform detection in {path}")
        leading_kw = match.group(1)
        replacement = (
            '    # PANDA_D4_PLATFORM_DETECTION\n'
            f'    {leading_kw} "panda_pickplace_d4" in cmd_args or "panda_d4" in cmd_args:\n'
            '        return "PANDA_D4"\n'
            '    elif "libero" in cmd_args:\n'
            '        return "LIBERO"\n'
            '    elif "aloha" in cmd_args:\n'
        )
        text = text[: match.start()] + replacement + text[match.end() :]

    if 'if ROBOT_PLATFORM == "PANDA_D4":' not in text:
        pattern = re.compile(
            r'(if|elif) ROBOT_PLATFORM == "LIBERO":\n'
            r'    constants = LIBERO_CONSTANTS\n'
        )
        match = pattern.search(text)
        if match is None:
            raise RuntimeError(f"Could not patch platform constants in {path}")
        leading_kw = match.group(1)
        replacement = (
            f'{leading_kw} ROBOT_PLATFORM == "PANDA_D4":\n'
            '    constants = PANDA_D4_CONSTANTS\n'
            'elif ROBOT_PLATFORM == "LIBERO":\n'
            '    constants = LIBERO_CONSTANTS\n'
        )
        text = text[: match.start()] + replacement + text[match.end() :]
    path.write_text(text, encoding="utf-8")


def _extend_sibling_dataset_condition(text: str, own_marker: str, suffix: str) -> str:
    """Add "panda_pickplace_d4" to a `name == "..."` / `name in (...)` guard that
    a sibling Panda dataset's setup script (e.g. D3) already installed here,
    instead of assuming this is the first such script to touch the file.
    Extends whichever earlier marker/condition is actually present, no matter
    which sibling dataset name(s) got there first, and stays idempotent
    (`own_marker` is inserted right after the first existing marker, so a
    rerun sees it and this whole helper is skipped by its caller)."""
    marker = re.search(r"# PANDA_D\d+_" + suffix + r"\n", text)
    condition = re.search(
        r'if name (==|in) (.+?) and "' + ("train" if suffix == "TRAIN_ONLY_STATISTICS" else "test")
        + r'" in builder\.info\.splits',
        text,
    )
    if marker is None or condition is None:
        raise RuntimeError(f"Could not find a sibling {suffix} block to extend")
    existing_names = re.findall(r'"panda_pickplace_d\d+"', condition.group(0))
    if '"panda_pickplace_d4"' not in existing_names:
        existing_names.append('"panda_pickplace_d4"')
    field = "train" if suffix == "TRAIN_ONLY_STATISTICS" else "test"
    new_condition = f'if name in ({", ".join(existing_names)}) and "{field}" in builder.info.splits'
    text = text[: condition.start()] + new_condition + text[condition.end() :]
    marker = re.search(r"# PANDA_D\d+_" + suffix + r"\n", text)
    line_start = text.rfind("\n", 0, marker.start()) + 1
    indent = text[line_start : marker.start()]
    text = text[: marker.end()] + f"{indent}{own_marker}\n" + text[marker.end() :]
    return text


def patch_official_splits(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if "# PANDA_D4_TRAIN_ONLY_STATISTICS" not in text:
        old = '''    elif dataset_statistics is None:
        full_dataset = dl.DLataset.from_rlds(
            builder, split="all", shuffle=False, num_parallel_reads=num_parallel_reads
        ).traj_map(restructure, num_parallel_calls)
'''
        new = '''    elif dataset_statistics is None:
        # PANDA_D4_TRAIN_ONLY_STATISTICS
        statistics_split = (
            "train"
            if name == "panda_pickplace_d4" and "train" in builder.info.splits
            else "all"
        )
        full_dataset = dl.DLataset.from_rlds(
            builder,
            split=statistics_split,
            shuffle=False,
            num_parallel_reads=num_parallel_reads,
        ).traj_map(restructure, num_parallel_calls)
'''
        if old in text:
            text = text.replace(old, new, 1)
        else:
            text = _extend_sibling_dataset_condition(
                text, "# PANDA_D4_TRAIN_ONLY_STATISTICS", "TRAIN_ONLY_STATISTICS"
            )

    if "# PANDA_D4_OFFICIAL_SPLITS" not in text:
        # Anchored to the start of the line: a naive substring check here
        # can spuriously match inside a sibling dataset's own already-patched
        # (more deeply indented) copy of this same line -- see the identical
        # 8-vs-4-space "split = ..." line a sibling patch nests under its own
        # "else:" below.
        pristine = re.compile(r'(?m)^    split = "train" if train else "val"\n')
        match = pristine.search(text)
        if match is not None:
            new = '''    # PANDA_D4_OFFICIAL_SPLITS
    if name == "panda_pickplace_d4" and "test" in builder.info.splits:
        split = "train" if train else "test"
    else:
        split = "train" if train else "val"
'''
            text = text[: match.start()] + new + text[match.end() :]
        else:
            text = _extend_sibling_dataset_condition(
                text, "# PANDA_D4_OFFICIAL_SPLITS", "OFFICIAL_SPLITS"
            )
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
        "constants": root / "prismatic/vla/constants.py",
        "dataset": root / "prismatic/vla/datasets/rlds/dataset.py",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
        backup_once(path)

    patch_config(paths["config"])
    patch_transform(paths["transform"])
    patch_mixture(paths["mixture"])
    patch_constants(paths["constants"])
    patch_official_splits(paths["dataset"])

    for path in paths.values():
        py_compile.compile(str(path), doraise=True)
        print("Patched and compiled:", path)
    print("OPENVLA_OFT_D4_REGISTRATION_INSTALLED")


if __name__ == "__main__":
    main()
