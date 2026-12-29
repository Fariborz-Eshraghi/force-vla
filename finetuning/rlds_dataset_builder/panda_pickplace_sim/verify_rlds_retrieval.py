import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow_datasets as tfds


TFDS_DATA_DIR = Path(os.environ.get("TFDS_DATA_DIR", r"D:\Origins\Polimi\Thesis\Codes\RLDS_TFDS"))
PREVIEW_DIR = TFDS_DATA_DIR / "panda_pickplace_sim" / "retrieval_check_previews"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def _decode_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "decode"):
        return value.decode("utf-8")
    return str(value)


def _load_raw_rows(raw_episode_dir):
    steps_path = Path(raw_episode_dir) / "steps.jsonl"
    return [json.loads(line) for line in steps_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_raw_image(raw_episode_dir, rel_path):
    return np.asarray(Image.open(Path(raw_episode_dir) / rel_path).convert("RGB"), dtype=np.uint8)


def _image_diff_stats(retrieved, raw):
    retrieved = retrieved.astype(np.int16)
    raw = raw.astype(np.int16)
    diff = np.abs(retrieved - raw)
    return {
        "max_abs": int(diff.max()),
        "mean_abs": float(diff.mean()),
        "p95_abs": float(np.percentile(diff, 95)),
    }


def _assert(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_split(split):
    ds = tfds.load("panda_pickplace_sim", split=split, data_dir=str(TFDS_DATA_DIR))
    results = []
    for episode_index, episode in enumerate(tfds.as_numpy(ds)):
        steps = list(episode["steps"])
        raw_episode_dir = _decode_text(episode["episode_metadata"]["raw_episode_dir"])
        raw_rows = _load_raw_rows(raw_episode_dir)

        _assert(len(steps) == len(raw_rows), f"{split} episode {episode_index}: step count mismatch")
        _assert(len(steps) > 0, f"{split} episode {episode_index}: empty episode")

        actions = np.asarray([step["action"] for step in steps], dtype=np.float32)
        raw_actions = np.asarray([row["action"] for row in raw_rows], dtype=np.float32)
        _assert(actions.shape == raw_actions.shape == (len(steps), 7), f"{split}: bad action shape {actions.shape}")
        _assert(np.allclose(actions, raw_actions, atol=1e-7), f"{split}: action values changed during RLDS conversion")

        _assert(bool(steps[0]["is_first"]) is True, f"{split}: first step is_first is not True")
        _assert(bool(steps[-1]["is_last"]) is True, f"{split}: last step is_last is not True")
        _assert(bool(steps[-1]["is_terminal"]) is True, f"{split}: last step is_terminal is not True")
        _assert(sum(bool(step["is_first"]) for step in steps) == 1, f"{split}: wrong is_first count")
        _assert(sum(bool(step["is_last"]) for step in steps) == 1, f"{split}: wrong is_last count")

        instruction = _decode_text(steps[0]["language_instruction"])
        _assert(instruction == raw_rows[0]["language_instruction"], f"{split}: language instruction changed")

        for step_i, step in enumerate(steps):
            image = step["observation"]["image"]
            wrist = step["observation"]["wrist_image"]
            state = step["observation"]["state"]
            _assert(image.shape == (480, 640, 3), f"{split} step {step_i}: bad image shape {image.shape}")
            _assert(wrist.shape == (256, 256, 3), f"{split} step {step_i}: bad wrist image shape {wrist.shape}")
            _assert(image.dtype == np.uint8, f"{split} step {step_i}: image dtype is {image.dtype}")
            _assert(wrist.dtype == np.uint8, f"{split} step {step_i}: wrist dtype is {wrist.dtype}")
            _assert(state.shape == (7,), f"{split} step {step_i}: bad state shape {state.shape}")
            _assert(np.isfinite(state).all(), f"{split} step {step_i}: nonfinite state")
            _assert(np.isfinite(step["action"]).all(), f"{split} step {step_i}: nonfinite action")
            _assert(float(image.std()) > 5.0, f"{split} step {step_i}: third-person image looks blank")
            _assert(float(wrist.std()) > 5.0, f"{split} step {step_i}: wrist image looks blank")

        sampled_indices = sorted(set([0, len(steps) // 2, len(steps) - 1]))
        image_diffs = []
        wrist_diffs = []
        for step_i in sampled_indices:
            step = steps[step_i]
            raw_row = raw_rows[step_i]
            raw_image = _load_raw_image(raw_episode_dir, raw_row["image_before_action"]["third_person"])
            raw_wrist = _load_raw_image(raw_episode_dir, raw_row["image_before_action"]["agentic"])
            image_diffs.append(_image_diff_stats(step["observation"]["image"], raw_image))
            wrist_diffs.append(_image_diff_stats(step["observation"]["wrist_image"], raw_wrist))

            Image.fromarray(step["observation"]["image"]).save(
                PREVIEW_DIR / f"{split}_episode{episode_index:03d}_step{step_i:03d}_third_person_from_tfrecord.jpg",
                quality=95,
            )
            Image.fromarray(step["observation"]["wrist_image"]).save(
                PREVIEW_DIR / f"{split}_episode{episode_index:03d}_step{step_i:03d}_wrist_from_tfrecord.jpg",
                quality=95,
            )

        results.append(
            {
                "split": split,
                "episode_index": episode_index,
                "num_steps": len(steps),
                "raw_episode_dir": raw_episode_dir,
                "instruction": instruction,
                "action_shape": list(actions.shape),
                "action_gripper_min": float(actions[:, 6].min()),
                "action_gripper_max": float(actions[:, 6].max()),
                "rotation_abs_max": np.max(np.abs(actions[:, 3:6]), axis=0).astype(float).tolist(),
                "third_person_mean_abs_diff_on_samples": float(np.mean([d["mean_abs"] for d in image_diffs])),
                "third_person_max_abs_diff_on_samples": int(max(d["max_abs"] for d in image_diffs)),
                "wrist_mean_abs_diff_on_samples": float(np.mean([d["mean_abs"] for d in wrist_diffs])),
                "wrist_max_abs_diff_on_samples": int(max(d["max_abs"] for d in wrist_diffs)),
            }
        )
    return results


def main():
    builder = tfds.builder("panda_pickplace_sim", data_dir=str(TFDS_DATA_DIR))
    print("Dataset:", builder.info.full_name)
    print("Data dir:", builder.data_dir)
    print("Splits:", builder.info.splits)

    all_results = []
    for split in ["train", "test"]:
        split_results = verify_split(split)
        _assert(split_results, f"No episodes found in split {split}")
        all_results.extend(split_results)

    print("\nRetrieval verification passed.")
    print("Preview images saved to:", PREVIEW_DIR)
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
