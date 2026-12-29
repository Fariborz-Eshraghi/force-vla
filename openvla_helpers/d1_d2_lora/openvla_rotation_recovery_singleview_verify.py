#!/usr/bin/env python3
"""Verify OpenVLA pairing for the rotation/recovery TFDS dataset."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import inspect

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
    # Preserve the original data because the transform modifies trajectory in place.
    original_actions = trajectory["action"].numpy().copy()
    original_images = trajectory["observation"]["image"].numpy().copy()
    original_language = trajectory["language_instruction"].numpy().copy()
    original_count = int(original_actions.shape[0])

    if original_count != 86:
        raise AssertionError(
            f"Expected the first episode to contain 86 steps, got {original_count}"
        )

    transform = OXE_STANDARDIZATION_TRANSFORMS[args.dataset_name]
    source = inspect.getsource(transform)

    # Prove that the transform does not read or duplicate the wrist view.
    for forbidden in ("wrist_image", "tf.stack", "tf.repeat"):
        if forbidden in source:
            raise AssertionError(
                f"Single-view transform still contains {forbidden!r}"
            )

    transformed = transform(trajectory)
    transformed_actions = transformed["action"].numpy()
    transformed_images = transformed["observation"]["image"].numpy()
    transformed_language = transformed["language_instruction"].numpy()

    expected_actions = original_actions.copy()
    expected_actions[:, -1] = np.clip(
        expected_actions[:, -1], 0.0, 1.0
    )

    # One input step must remain one training sample.
    if transformed_actions.shape != (original_count, 7):
        raise AssertionError(
            f"Unexpected action shape: {transformed_actions.shape}"
        )

    if transformed_images.shape[0] != original_count:
        raise AssertionError(
            f"Expected {original_count} images, got "
            f"{transformed_images.shape[0]}"
        )

    np.testing.assert_allclose(
        transformed_actions,
        expected_actions,
        atol=0,
        rtol=0,
    )
    np.testing.assert_array_equal(
        transformed_images,
        original_images,
    )
    np.testing.assert_array_equal(
        transformed_language,
        original_language,
    )

    if not np.all(
        np.max(np.abs(transformed_actions[:, 3:6]), axis=0) > 1e-4
    ):
        raise AssertionError("A rotational action axis was lost")

    # Verify the same behavior through the real dlimp/OpenVLA input path.
    encoded = dl.DLataset.from_rlds(
        builder,
        split="train",
        shuffle=False,
        num_parallel_reads=1,
    ).traj_map(transform, num_parallel_calls=1)

    encoded_episode = next(iter(encoded.take(1)))
    encoded_actions = encoded_episode["action"].numpy()
    encoded_images = encoded_episode["observation"]["image"].numpy()

    if encoded_actions.shape != (original_count, 7):
        raise AssertionError(
            f"Unexpected encoded action shape: {encoded_actions.shape}"
        )

    if encoded_images.shape[0] != original_count:
        raise AssertionError(
            f"Unexpected encoded image count: {encoded_images.shape}"
        )

    np.testing.assert_allclose(
        encoded_actions,
        expected_actions,
        atol=0,
        rtol=0,
    )

    config = OXE_DATASET_CONFIGS[args.dataset_name]
    if config["image_obs_keys"]["primary"] != "image":
        raise AssertionError(
            "OpenVLA primary image is not observation['image']"
        )

    print("Dataset:", builder.info.full_name)
    print(f"Official splits: train={train_count}, test={test_count}")
    print(f"First episode: {original_count} -> {original_count} samples")
    print('Camera: third-person observation["image"]')
    print(
        "Rotation max abs rad:",
        np.max(
            np.abs(transformed_actions[:, 3:6]), axis=0
        ).astype(float).tolist(),
    )
    print("OPENVLA_ROTATION_RECOVERY_SINGLE_VIEW_VERIFIED")

if __name__ == "__main__":
    main()

