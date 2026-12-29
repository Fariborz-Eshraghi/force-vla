#!/usr/bin/env python3
"""Cache the expanded T4 corpus and train a fresh leakage-safe small CNN+TCN."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))  # find the project folder
from paths import DATA_DIR, RESULTS_DIR, PROJECT_DIR  # noqa: E402

import fcntl
import json
import os
import sys
import time
import traceback
from pathlib import Path


PROJECT_ROOT = PROJECT_DIR
DATASET_DIR = DATA_DIR / "T3" / "baseline"
RUN_DIR = RESULTS_DIR / "world_model_runs" / "v2" / "small_cnn_t4_3443_leakfree"
CHECKPOINT = RUN_DIR / "tcn.pt"
LOCK_PATH = RESULTS_DIR / "logs/.train_small_cnn_t4_leakfree.lock"


def main() -> None:
    os.chdir(PROJECT_ROOT)
    lock_handle = LOCK_PATH.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another cache/training process holds {LOCK_PATH}")
    lock_handle.write(str(os.getpid()))
    lock_handle.flush()

    from contact_world_model.data import WorldModelWindowDataset
    from contact_world_model.preprocessing import prepare_all_caches
    from contact_world_model.training import TrainConfig, best_checkpoint_path, train

    print(f"PIPELINE_PID={os.getpid()}", flush=True)
    print(f"PIPELINE_STARTED={time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"PIPELINE_DATASET={DATASET_DIR}", flush=True)
    print(f"PIPELINE_CHECKPOINT={CHECKPOINT}", flush=True)

    cache_started = time.time()
    _, manifest = prepare_all_caches(DATASET_DIR, overwrite=False, progress_every=100)
    cache_seconds = time.time() - cache_started
    summary = {
        "train": manifest["train_size"],
        "val": manifest["val_size"],
        "test": manifest["test_size"],
        "excluded": manifest.get("excluded_size", 0),
    }
    print(f"PIPELINE_MANIFEST={json.dumps(summary, sort_keys=True)}", flush=True)
    print(f"PIPELINE_CACHE_SECONDS={cache_seconds:.1f}", flush=True)

    expected = {"train": 2957, "val": 50, "test": 50, "excluded": 386}
    if summary != expected:
        raise RuntimeError(f"Refusing to train on unexpected split: {summary}; expected {expected}")

    window_counts = {
        split: len(
            WorldModelWindowDataset(
                DATASET_DIR, manifest, split, window_len=24, cache_size=1
            )
        )
        for split in ("train", "val", "test")
    }
    print(f"PIPELINE_WINDOWS={json.dumps(window_counts, sort_keys=True)}", flush=True)
    # WorldModelWindowDataset appends the final valid window when the configured stride does not
    # land exactly on the episode boundary, so this is slightly larger than floor-counting every
    # episode independently.
    if window_counts["train"] != 193331:
        raise RuntimeError(
            f"Refusing to train on unexpected training-window count: {window_counts['train']}"
        )

    config = TrainConfig(
        backbone="small_cnn",
        temporal_type="tcn",
        epochs=6,
        batch_size=64,
        window_len=24,
        learning_rate=3e-4,
        num_workers=6,
        episode_cache_size=2,
        log_every=50,
    )
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"PIPELINE_TRAIN_CONFIG={json.dumps(config.__dict__, sort_keys=True)}", flush=True)
    train_started = time.time()
    _, history, train_seconds = train(
        DATASET_DIR,
        manifest,
        config,
        CHECKPOINT,
        device="cuda",
        resume=False,
    )
    print(f"PIPELINE_TRAIN_SECONDS={train_seconds:.1f}", flush=True)
    print(f"PIPELINE_TOTAL_SECONDS={time.time() - cache_started:.1f}", flush=True)
    print(f"PIPELINE_EPOCHS_COMPLETED={len(history)}", flush=True)
    print(f"PIPELINE_BEST_CHECKPOINT={best_checkpoint_path(CHECKPOINT)}", flush=True)
    print(f"PIPELINE_COMPLETE={time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
