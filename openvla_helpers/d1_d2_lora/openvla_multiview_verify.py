#!/usr/bin/env python3
"""Verify paired-view action alignment before OpenVLA fine-tuning."""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--dataset-name", default="panda_pickplace_sim")
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo.resolve()))
    from prismatic.vla.datasets.rlds.oxe import get_oxe_dataset_kwargs_and_weights
    from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
    from prismatic.vla.datasets.rlds.oxe.transforms import OXE_STANDARDIZATION_TRANSFORMS
    import dlimp as dl

    builder = tfds.builder(args.dataset_name, data_dir=str(args.data_root))
    train_episodes = int(builder.info.splits["train"].num_examples)
    test_episodes = int(builder.info.splits["test"].num_examples)
    print("TFDS builder:", builder.info.full_name)
    print(f"Official splits: train={train_episodes} episodes, test={test_episodes} episodes")
    if (train_episodes, test_episodes) != (270, 30):
        raise AssertionError(f"Expected 270/30 episodes, found {train_episodes}/{test_episodes}")

    raw_dataset = tfds.load(
        args.dataset_name,
        split="train",
        data_dir=str(args.data_root),
        shuffle_files=False,
    )
    episode = next(iter(raw_dataset.take(1)))
    trajectory = next(iter(episode["steps"].batch(1000)))
    original_actions = trajectory["action"].numpy()
    original_count = original_actions.shape[0]

    transform = OXE_STANDARDIZATION_TRANSFORMS[args.dataset_name]
    paired = transform(trajectory)
    paired_actions = paired["action"].numpy()
    paired_images = paired["observation"]["image"].numpy()
    paired_language = paired["language_instruction"].numpy()

    if paired_actions.shape[0] != 2 * original_count:
        raise AssertionError(
            f"Expected {2 * original_count} paired transitions, found {paired_actions.shape[0]}"
        )
    np.testing.assert_allclose(paired_actions[0::2], original_actions, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(paired_actions[1::2], original_actions, atol=0.0, rtol=0.0)
    if not np.array_equal(paired_language[0::2], paired_language[1::2]):
        raise AssertionError("Third-person/wrist instruction pairs are not identical")

    first_pair_difference = float(
        np.mean(np.abs(paired_images[0].astype(np.float32) - paired_images[1].astype(np.float32)))
    )
    if first_pair_difference < 1.0:
        raise AssertionError("Paired images appear identical; wrist view was not inserted")

    # OpenVLA reads encoded JPEG strings through dlimp. Verify that path too;
    # its image tensors intentionally have shape [time] until frame decoding.
    encoded_dataset = dl.DLataset.from_rlds(
        builder,
        split="train",
        shuffle=False,
        num_parallel_reads=1,
    ).traj_map(transform, num_parallel_calls=1)
    encoded_episode = next(iter(encoded_dataset.take(1)))
    encoded_actions = encoded_episode["action"].numpy()
    encoded_images = encoded_episode["observation"]["image"].numpy()
    if encoded_images.ndim != 1 or encoded_images.shape[0] != 2 * original_count:
        raise AssertionError(f"Unexpected dlimp paired-image shape: {encoded_images.shape}")
    np.testing.assert_allclose(encoded_actions[0::2], original_actions, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(encoded_actions[1::2], original_actions, atol=0.0, rtol=0.0)

    config = OXE_DATASET_CONFIGS[args.dataset_name]
    if config["image_obs_keys"]["primary"] != "image":
        raise AssertionError("OpenVLA primary image must point to the interleaved image stream")

    kwargs, weights = get_oxe_dataset_kwargs_and_weights(
        args.data_root,
        [(args.dataset_name, 1.0)],
        load_camera_views=("primary",),
        load_depth=False,
        load_proprio=False,
        load_language=True,
    )
    serializable = {key: str(value) for key, value in kwargs[0].items() if key != "standardize_fn"}

    original_train_transitions = train_episodes * original_count
    paired_train_transitions = 2 * original_train_transitions
    print(f"One episode: {original_count} original -> {paired_actions.shape[0]} paired transitions")
    print(f"Training set: {original_train_transitions} original -> {paired_train_transitions} paired transitions")
    print("Pair order: third_t, wrist_t, third_t+1, wrist_t+1, ...")
    print("First pair mean pixel difference:", round(first_pair_difference, 2))
    print("dlimp encoded paired-image shape:", encoded_images.shape)
    print("OpenVLA dataset kwargs:")
    print(json.dumps(serializable, indent=2))
    print("Weights:", weights)
    print("MULTIVIEW_PAIRING_VERIFIED")


if __name__ == "__main__":
    main()
