"""Unattended T4 small-CNN training entry point for the persistent OpenVLA31 kernel."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))  # find the project folder
from paths import DATA_DIR, RESULTS_DIR, PROJECT_DIR  # noqa: E402

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from contact_world_model.data import build_or_update_manifest
from contact_world_model.evaluation import SELECTION_METRIC
from contact_world_model.training import TrainConfig, best_checkpoint_path, train


PROJECT_ROOT = PROJECT_DIR
DATASET_DIR = DATA_DIR / "T3" / "baseline"
RUN_DIR = RESULTS_DIR / "world_model_runs" / "v3" / "small_cnn_t4_slip2mm_earlystop"
CHECKPOINT = RUN_DIR / "tcn.pt"


def main() -> None:
    torch.set_float32_matmul_precision("high")
    manifest = build_or_update_manifest(DATASET_DIR)
    stats = manifest["stats"]
    excluded = manifest.get("excluded_episodes", [])

    # Fail rather than silently train on a stale/incomplete dataset or a validation set with too
    # little slip support for reliable early stopping.
    if manifest["train_size"] < 2900:
        raise RuntimeError(f"Expected near-3,000 training episodes, got {manifest['train_size']}")
    if manifest["val_size"] != 50 or manifest["test_size"] != 50:
        raise RuntimeError(
            f"Expected sealed 50/50 val/test splits, got {manifest['val_size']}/{manifest['test_size']}"
        )
    if stats["val"]["slip_positive"] < 1000:
        raise RuntimeError(
            "Validation slip support is unexpectedly small; refusing unreliable checkpoint selection"
        )
    if len(excluded) < 1:
        raise RuntimeError("Expected held-out-seed DROPO replays to be quarantined")
    if CHECKPOINT.exists():
        raise FileExistsError(
            f"Fresh-label run checkpoint already exists: {CHECKPOINT}. "
            "Choose resume explicitly instead of overwriting it."
        )

    config = TrainConfig(
        backbone="small_cnn",
        temporal_type="tcn",
        epochs=20,
        batch_size=64,
        window_len=24,
        learning_rate=3e-4,
        weight_decay=1e-4,
        num_workers=6,
        episode_cache_size=2,
        use_amp=True,
        log_every=50,
        seed=20260925,
        grad_clip_norm=1.0,
        warmup_steps=500,
        min_lr_ratio=0.05,
        save_every_epoch=True,
        early_stopping_patience=4,
        early_stopping_min_delta=0.01,
        early_stopping_min_epochs=8,
        max_wall_hours=23.0,
    )

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    run_metadata = {
        "started_at": datetime.now().astimezone().isoformat(),
        "dataset_dir": str(DATASET_DIR),
        "checkpoint": str(CHECKPOINT),
        "selection_metric": SELECTION_METRIC,
        "train_config": asdict(config),
        "dataset": {
            "raw_cached_episodes": len(manifest["episodes"]) + len(excluded),
            "train_episodes": manifest["train_size"],
            "validation_episodes": manifest["val_size"],
            "test_episodes": manifest["test_size"],
            "excluded_replays": len(excluded),
            "train_frames": stats["train"]["frames"],
            "validation_frames": stats["val"]["frames"],
            "train_slip_positive_frames": stats["train"]["slip_positive"],
            "validation_slip_positive_frames": stats["val"]["slip_positive"],
        },
    }
    (RUN_DIR / "run_config.json").write_text(json.dumps(run_metadata, indent=2))

    print("OPENVLA31_T4_TRAINING_START", json.dumps(run_metadata, indent=2), flush=True)
    model, history, seconds = train(
        DATASET_DIR,
        manifest,
        config,
        CHECKPOINT,
        device="cuda",
        resume=False,
    )
    print(
        "OPENVLA31_T4_TRAINING_DONE",
        json.dumps(
            {
                "elapsed_hours": seconds / 3600,
                "history_records": len(history),
                "last_checkpoint": str(CHECKPOINT),
                "best_checkpoint": str(best_checkpoint_path(CHECKPOINT)),
            },
            indent=2,
        ),
        flush=True,
    )
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
