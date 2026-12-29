#!/usr/bin/env python3
"""Verify OpenVLA pairing for the rotation/recovery TFDS dataset."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")
import tensorflow_datasets as tfds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--dataset-name", default="panda_pickplace_rotation_recovery"
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo.resolve()))
    import dlimp as dl
    from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
    from prismatic.vla.datasets.rlds.oxe.transforms import (
        OXE_STANDARDIZATION_TRANSFORMS,
    )

    builder = tfds.builder(args.dataset_name, data_dir=str(args.data_root))
    train_count = int(builder.info.splits["train"].num_examples)
    test_count = int(builder.info.splits["test"].num_examples)
    if train_count <= 0 or test_count <= 0:
        raise AssertionError(
            f"Expected nonempty official train/test splits, got {train_count}/{test_count}"
        )

    dataset = tfds.load(
        args.dataset_name,
        split="train",
        data_dir=str(args.data_root),
        shuffle_files=False,
    )
    episode = next(iter(dataset.take(1)))
    trajectory = next(iter(episode["steps"].batch(2000)))
    original_actions = trajectory["action"].numpy()
    original_count = int(original_actions.shape[0])

    transform = OXE_STANDARDIZATION_TRANSFORMS[args.dataset_name]
    paired = transform(trajectory)
    paired_actions = paired["action"].numpy()
    paired_images = paired["observation"]["image"].numpy()
    paired_language = paired["language_instruction"].numpy()
    if paired_actions.shape != (2 * original_count, 7):
        raise AssertionError(f"Unexpected paired action shape: {paired_actions.shape}")
    np.testing.assert_allclose(paired_actions[0::2], original_actions, atol=0, rtol=0)
    np.testing.assert_allclose(paired_actions[1::2], original_actions, atol=0, rtol=0)
    if not np.array_equal(paired_language[0::2], paired_language[1::2]):
        raise AssertionError("Paired instructions differ")
    if not np.all(np.max(np.abs(paired_actions[:, 3:6]), axis=0) > 1e-4):
        raise AssertionError("A rotation axis was lost in the paired transform")

    first_pair_difference = float(
        np.mean(
            np.abs(
                paired_images[0].astype(np.float32)
                - paired_images[1].astype(np.float32)
            )
        )
    )
    if first_pair_difference < 1.0:
        raise AssertionError("Third-person and wrist images appear identical")

    encoded = dl.DLataset.from_rlds(
        builder,
        split="train",
        shuffle=False,
        num_parallel_reads=1,
    ).traj_map(transform, num_parallel_calls=1)
    encoded_episode = next(iter(encoded.take(1)))
    encoded_actions = encoded_episode["action"].numpy()
    encoded_images = encoded_episode["observation"]["image"].numpy()
    if encoded_images.shape != (2 * original_count,):
        raise AssertionError(f"Unexpected encoded image shape: {encoded_images.shape}")
    np.testing.assert_allclose(encoded_actions, paired_actions, atol=0, rtol=0)

    config = OXE_DATASET_CONFIGS[args.dataset_name]
    if config["image_obs_keys"]["primary"] != "image":
        raise AssertionError("OpenVLA primary image is not the paired image stream")

    print("Dataset:", builder.info.full_name)
    print(f"Official splits: train={train_count}, test={test_count}")
    print(f"First episode: {original_count} -> {2 * original_count} samples")
    print("Pair order: third_t, wrist_t, third_t+1, wrist_t+1, ...")
    print("First pair mean pixel difference:", round(first_pair_difference, 2))
    print(
        "Rotation max abs rad:",
        np.max(np.abs(paired_actions[:, 3:6]), axis=0).astype(float).tolist(),
    )
    print("OPENVLA_ROTATION_RECOVERY_PAIRING_VERIFIED")


if __name__ == "__main__":
    main()

