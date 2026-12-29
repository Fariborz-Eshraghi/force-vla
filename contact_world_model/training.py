"""Memory-bounded training and checkpointing shared by smoke and full notebook runs."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import LABEL_COMPATIBLE_MANIFEST_VERSIONS, MANIFEST_VERSION, WorldModelWindowDataset
from .evaluation import (
    SELECTION_METRIC,
    collect_predictions,
    eval_context_frames,
    forward_batch,
    move_to_device,
    validation_summary,
)
from .losses import LossConfig, compute_losses
from .model import build_model


@dataclass
class TrainConfig:
    backbone: str = "small_cnn"
    temporal_type: str = "tcn"
    epochs: int = 12
    batch_size: int = 64
    window_len: int = 24
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 6
    episode_cache_size: int = 2
    use_amp: bool = True
    log_every: int = 50
    validation_every_steps: int | None = None
    max_steps: int | None = None
    validation_max_batches: int | None = None
    seed: int = 20260923
    grad_clip_norm: float = 1.0
    warmup_steps: int = 500
    min_lr_ratio: float = 0.05
    # Learning rate for PRETRAINED backbone weights only (Sparsh's ViT). None = same as
    # learning_rate. Everything randomly initialized (flow branch, fusion, TCN, heads) always
    # uses learning_rate -- at a pretrained-backbone rate like 1e-5 those would barely train.
    backbone_learning_rate: float | None = None
    save_every_epoch: bool = True  # also keep <run>_epochNN.pt (weights only) for every epoch
    # Stop only on epoch boundaries, after the validation composite has failed to improve by at
    # least min_delta for patience epochs. None disables validation-based early stopping.
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0
    early_stopping_min_epochs: int = 1
    # A guard for unattended runs. Checked before starting each epoch, so the current epoch and
    # its checkpoint always finish cleanly. None disables the guard.
    max_wall_hours: float | None = None


def make_loaders(
    dataset_dir: Path,
    manifest: dict,
    config: TrainConfig,
    include_test: bool = False,
) -> tuple:
    train_dataset = WorldModelWindowDataset(
        dataset_dir,
        manifest,
        "train",
        window_len=config.window_len,
        cache_size=config.episode_cache_size,
    )
    # Evaluation windows overlap by exactly the unscored causal-context frames, so each frame is
    # scored once, with history (see evaluation.eval_context_frames).
    eval_stride = config.window_len - eval_context_frames(config.window_len)
    validation_dataset = WorldModelWindowDataset(
        dataset_dir,
        manifest,
        "val",
        window_len=config.window_len,
        stride=eval_stride,
        cache_size=config.episode_cache_size,
    )
    # Non-persistent workers release RAM at each completed/aborted iterator. Validation remains
    # single-process so it cannot double the worker/cache footprint while training workers exist.
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=config.num_workers,
        persistent_workers=False,
        prefetch_factor=2 if config.num_workers else None,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
    )
    if not include_test:
        return train_dataset, validation_dataset, train_loader, validation_loader
    test_dataset = WorldModelWindowDataset(
        dataset_dir,
        manifest,
        "test",
        window_len=config.window_len,
        stride=eval_stride,
        cache_size=config.episode_cache_size,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
    )
    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        train_loader,
        validation_loader,
        test_loader,
    )


def _lr_lambda(config: TrainConfig, total_steps: int):
    warmup = max(1, min(config.warmup_steps, total_steps // 10))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return config.min_lr_ratio + (1 - config.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


def _pretrained_parameter_names(model: torch.nn.Module) -> set[str]:
    """Sparsh's pretrained ViT lives at encoder.backbone.encoder.*; small_cnn has none."""
    return {name for name, _ in model.named_parameters() if name.startswith("encoder.backbone.encoder.")}


def _make_optimizer(model: torch.nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    pretrained = _pretrained_parameter_names(model)
    if config.backbone_learning_rate is None or not pretrained:
        groups = [{"params": list(model.parameters()), "lr": config.learning_rate}]
    else:
        groups = [
            {"params": [p for n, p in model.named_parameters() if n in pretrained],
             "lr": config.backbone_learning_rate},
            {"params": [p for n, p in model.named_parameters() if n not in pretrained],
             "lr": config.learning_rate},
        ]
    return torch.optim.AdamW(groups, weight_decay=config.weight_decay)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    completed_epochs: int,
    global_step: int,
    history: list[dict],
    train_config: TrainConfig,
    loss_config: LossConfig,
    best_score: float | None,
    include_optimizer: bool = True,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "completed_epochs": completed_epochs,
        "global_step": global_step,
        "history": history,
        "train_config": asdict(train_config),
        "loss_config": loss_config.to_dict(),
        "manifest_version": MANIFEST_VERSION,
        "best_score": best_score,
        "selection_metric": SELECTION_METRIC,
    }
    if include_optimizer:
        payload["optimizer"] = optimizer.state_dict()
        payload["scheduler"] = scheduler.state_dict()
    torch.save(payload, path)
    if include_optimizer:  # per-epoch weight snapshots don't each need their own history file
        path.with_name(f"{path.stem}_history.json").write_text(json.dumps(history, indent=2))


def best_checkpoint_path(checkpoint_path: Path) -> Path:
    checkpoint_path = Path(checkpoint_path)
    return checkpoint_path.with_name(f"{checkpoint_path.stem}_best{checkpoint_path.suffix}")


def train(
    dataset_dir: Path,
    manifest: dict,
    train_config: TrainConfig,
    checkpoint_path: Path,
    device: str = "cuda",
    resume: bool = True,
) -> tuple[torch.nn.Module, list[dict], float]:
    """Trains, validating every epoch. Writes <checkpoint> (latest, for resuming),
    <checkpoint>_best (lowest composite validation score -- see
    evaluation.composite_selection_score; use this one for evaluation), <checkpoint>_epochNN
    (weights of every epoch), and <checkpoint>_train.log (everything printed here, so progress
    can be followed with `tail -f` even when the notebook output isn't visible)."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_train.log")

    if train_config.early_stopping_patience is not None and train_config.early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be >= 1 or None")
    if train_config.early_stopping_min_delta < 0:
        raise ValueError("early_stopping_min_delta must be >= 0")
    if train_config.early_stopping_min_epochs < 1:
        raise ValueError("early_stopping_min_epochs must be >= 1")
    if train_config.max_wall_hours is not None and train_config.max_wall_hours <= 0:
        raise ValueError("max_wall_hours must be > 0 or None")

    def log(message: str) -> None:
        print(message, flush=True)
        with open(log_path, "a") as handle:
            handle.write(message + "\n")

    torch.manual_seed(train_config.seed)
    loss_config = LossConfig.from_manifest(manifest)
    train_dataset, validation_dataset, train_loader, validation_loader = make_loaders(
        dataset_dir, manifest, train_config
    )
    train_stats = manifest["stats"]["train"]
    model = build_model(
        train_config.backbone,
        temporal_type=train_config.temporal_type,
        position_mean_mm=train_stats["pose_position_mean_mm"],
        position_std_mm=train_stats["pose_position_std_mm"],
    ).to(device)
    optimizer = _make_optimizer(model, train_config)
    total_steps = len(train_loader) * train_config.epochs
    if train_config.max_steps is not None:
        total_steps = min(total_steps, train_config.max_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(train_config, total_steps))

    completed_epochs = 0
    global_step = 0
    history: list[dict] = []
    best_score: float | None = None
    epochs_without_improvement = 0
    if resume and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if checkpoint.get("manifest_version") != MANIFEST_VERSION:
            raise RuntimeError(
                f"{checkpoint_path} was trained with the old (v1) labels/split. Use a new "
                "checkpoint path or pass resume=False."
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        completed_epochs = int(checkpoint.get("completed_epochs", 0))
        global_step = int(checkpoint.get("global_step", 0))
        history = checkpoint.get("history", [])
        best_score = checkpoint.get("best_score")
        if checkpoint.get("selection_metric") != SELECTION_METRIC:
            best_score = None  # an older run ranked checkpoints by raw validation loss
        elif best_score is not None:
            # Reconstruct the patience counter from epoch-end validation history so resuming an
            # interrupted run preserves its overfitting guard without changing checkpoint format.
            running_best: float | None = None
            for item in history:
                if item.get("split") != "val_epoch_end" or "selection_score" not in item:
                    continue
                item_score = float(item["selection_score"])
                if (
                    running_best is None
                    or item_score < running_best - train_config.early_stopping_min_delta
                ):
                    running_best = item_score
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
        log(
            f"Resumed {checkpoint_path}: completed_epochs={completed_epochs}, "
            f"global_step={global_step}, best_val_loss={best_score}"
        )

    context = eval_context_frames(train_config.window_len)
    log(
        f"train windows={len(train_dataset):,}, val windows={len(validation_dataset):,}, "
        f"steps/epoch={len(train_loader):,}, total steps={total_steps:,}, "
        f"backbone={train_config.backbone}, temporal={train_config.temporal_type}, "
        f"parameters={sum(parameter.numel() for parameter in model.parameters()) / 1e6:.2f}M, "
        f"pos_weights: slip={loss_config.slip_pos_weight:.1f} lost={loss_config.lost_pos_weight:.1f} "
        f"onset={loss_config.onset_pos_weight:.1f}, "
        f"lr={[group['lr'] for group in optimizer.param_groups]}, "
        f"checkpoint selection={SELECTION_METRIC}"
    )
    if train_config.max_steps is not None and global_step >= train_config.max_steps:
        log("Checkpoint already meets max_steps; no optimizer step was run.")
        return model, history, 0.0

    def validate(epoch_index: int, split_name: str) -> dict:
        collected = collect_predictions(
            model,
            validation_loader,
            device,
            loss_config,
            max_batches=train_config.validation_max_batches,
            use_amp=train_config.use_amp,
            score_from=context,
        )
        metrics = validation_summary(collected)
        history.append({"step": global_step, "epoch": epoch_index, "split": split_name, **metrics})

        def rounded(value, digits=2):
            return None if value is None else round(value, digits)

        compact = {
            "score": round(metrics["selection_score"], 3),
            "loss_total": round(metrics["loss_total"], 4),
            "pos_err_mm": rounded(metrics["in_hand_position_error_mm"]),
            "rot_err_deg": rounded(metrics["in_hand_rotation_mae_deg"]),
            "grasp_pos_err_mm": rounded(metrics["grasp_pose_position_error_mm"]),
            "force_mae_n": round((metrics["right_force_mae_n"] + metrics["left_force_mae_n"]) / 2, 3),
            "lost_f1_tuned": round(metrics["object_lost_tuned"]["f1"], 3),
            "onset_f1_tuned": round(metrics["contact_onset_tuned"]["f1"], 3),
            "slip_f1_tuned": round(metrics["slip_tuned"]["f1"], 3),
        }
        log(f"  validation[{split_name}] step={global_step}: {compact}")
        return metrics

    amp_enabled = train_config.use_amp and str(device).startswith("cuda")
    started = time.time()
    steps_this_run = 0
    stopped_mid_epoch = False
    stopped_early = False
    stopped_for_wall_time = False
    last_epoch_index = max(completed_epochs - 1, 0)
    for epoch_index in range(completed_epochs, train_config.epochs):
        if (
            train_config.max_wall_hours is not None
            and time.time() - started >= train_config.max_wall_hours * 3600
        ):
            stopped_for_wall_time = True
            log(
                f"Wall-time guard reached before epoch {epoch_index}: "
                f"{(time.time() - started) / 3600:.2f} h >= {train_config.max_wall_hours:.2f} h."
            )
            break
        last_epoch_index = epoch_index
        model.train()
        for batch in train_loader:
            batch = move_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                predictions = forward_batch(model, batch)
                loss, component_losses = compute_losses(predictions, batch, loss_config)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            global_step += 1
            steps_this_run += 1

            if global_step % train_config.log_every == 0:
                elapsed = time.time() - started
                components = {name: round(value.item(), 4) for name, value in component_losses.items()}
                eta_min = (total_steps - global_step) * elapsed / max(steps_this_run, 1) / 60
                log(
                    f"epoch={epoch_index} step={global_step}/{total_steps} loss={loss.item():.4f} "
                    f"components={components} grad_norm={grad_norm.item():.2f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} "
                    f"[{elapsed / 60:.1f} min, {elapsed / steps_this_run * 1000:.0f} ms/step, "
                    f"ETA {eta_min:.0f} min + validation]"
                )

            if (
                train_config.validation_every_steps
                and global_step % train_config.validation_every_steps == 0
            ):
                validate(epoch_index, "val")

            if train_config.max_steps is not None and global_step >= train_config.max_steps:
                stopped_mid_epoch = True
                break

        if stopped_mid_epoch:
            break

        completed_epochs = epoch_index + 1
        metrics = validate(epoch_index, "val_epoch_end")
        score = metrics["selection_score"]
        is_best = (
            best_score is None
            or score < best_score - train_config.early_stopping_min_delta
        )
        if is_best:
            best_score = score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        save_checkpoint(
            checkpoint_path, model, optimizer, scheduler, completed_epochs, global_step,
            history, train_config, loss_config, best_score,
        )
        if train_config.save_every_epoch:
            save_checkpoint(
                checkpoint_path.with_name(f"{checkpoint_path.stem}_epoch{completed_epochs:02d}.pt"),
                model, optimizer, scheduler, completed_epochs, global_step, history,
                train_config, loss_config, best_score, include_optimizer=False,
            )
        if is_best:
            save_checkpoint(
                best_checkpoint_path(checkpoint_path), model, optimizer, scheduler,
                completed_epochs, global_step, history, train_config, loss_config, best_score,
            )
        log(
            f"=== epoch {epoch_index} done ({completed_epochs}/{train_config.epochs}), "
            f"val score {score:.3f} (lower is better){' -- new best, saved' if is_best else ''}, "
            f"patience={epochs_without_improvement}/"
            f"{train_config.early_stopping_patience or 'off'}, "
            f"{(time.time() - started) / 60:.1f} min elapsed ==="
        )
        if (
            train_config.early_stopping_patience is not None
            and completed_epochs >= train_config.early_stopping_min_epochs
            and epochs_without_improvement >= train_config.early_stopping_patience
        ):
            stopped_early = True
            log(
                f"Early stopping after {completed_epochs} epochs: validation score did not "
                f"improve by {train_config.early_stopping_min_delta:g} for "
                f"{epochs_without_improvement} epochs. Best score={best_score:.3f}."
            )
            break

    elapsed = time.time() - started
    if stopped_mid_epoch:
        # Smoke-test path (max_steps): validate once so best/last checkpoints both exist.
        metrics = validate(last_epoch_index, "val_final")
        best_score = metrics["selection_score"] if best_score is None else best_score
        for path in (checkpoint_path, best_checkpoint_path(checkpoint_path)):
            save_checkpoint(
                path, model, optimizer, scheduler, last_epoch_index, global_step,
                history, train_config, loss_config, best_score,
            )
    stop_reason = (
        "early stopping" if stopped_early else
        "wall-time guard" if stopped_for_wall_time else
        "max_steps" if stopped_mid_epoch else
        "epoch limit"
    )
    log(
        f"Training finished ({stop_reason}): {global_step} total steps, "
        f"{elapsed / 60:.1f} min this run."
    )
    return model, history, elapsed


def load_trained_model(checkpoint_path: Path, device: str = "cuda") -> tuple:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("manifest_version") not in LABEL_COMPATIBLE_MANIFEST_VERSIONS:
        raise RuntimeError(f"{checkpoint_path} was trained with the old (v1) labels/split.")
    train_config = TrainConfig(**checkpoint["train_config"])
    loss_config = LossConfig(**checkpoint["loss_config"])
    model = build_model(
        train_config.backbone,
        temporal_type=train_config.temporal_type,
    ).to(device)
    model.load_state_dict(checkpoint["model"])  # includes the pose-position mean/std buffers
    model.eval()
    return model, train_config, loss_config


@torch.no_grad()
def compare_checkpoints_on_validation(
    checkpoints: dict[str, Path],
    dataset_dir: Path,
    manifest: dict,
    output_path: Path | None = None,
    device: str = "cuda",
) -> dict:
    """Score trained runs on the VALIDATION split only (the test split stays sealed), with
    threshold-tuned event metrics and the same composite score used for checkpoint selection."""
    results: dict[str, dict] = {}
    for name, path in checkpoints.items():
        path = Path(path)
        if not path.is_file():
            results[name] = {"missing": str(path)}
            continue
        model, config, loss_config = load_trained_model(path, device)
        _, _, _, validation_loader = make_loaders(dataset_dir, manifest, config)
        collected = collect_predictions(
            model, validation_loader, device, loss_config, use_amp=config.use_amp,
            score_from=eval_context_frames(config.window_len),
        )
        checkpoint = torch.load(path, map_location="cpu")
        summary = validation_summary(collected)
        summary["checkpoint"] = str(path)
        summary["completed_epochs"] = checkpoint.get("completed_epochs")
        summary["backbone"] = config.backbone
        results[name] = summary
        del model
        torch.cuda.empty_cache()
    if output_path is not None:
        Path(output_path).write_text(json.dumps(results, indent=2))
    return results


def format_comparison(results: dict) -> str:
    header = (f"{'run':28s}{'epochs':>7s}{'score':>7s}{'pos mm':>8s}{'rot deg':>8s}{'grasp mm':>9s}"
              f"{'force N':>8s}{'lost F1':>8s}{'onset F1':>9s}{'slip F1*':>9s}")
    lines = [header]
    for name, r in results.items():
        if "missing" in r:
            lines.append(f"{name:28s}  (missing: {r['missing']})")
            continue
        force = (r["right_force_mae_n"] + r["left_force_mae_n"]) / 2
        lines.append(
            f"{name:28s}{r['completed_epochs']!s:>7s}{r['selection_score']:7.2f}"
            f"{r['in_hand_position_error_mm']:8.2f}{r['in_hand_rotation_mae_deg']:8.2f}"
            f"{r['grasp_pose_position_error_mm']:9.2f}{force:8.3f}"
            f"{r['object_lost_tuned']['f1']:8.3f}{r['contact_onset_tuned']['f1']:9.3f}"
            f"{r['slip_tuned']['f1']:9.3f}"
        )
    lines.append("score = composite, lower is better. F1s at the validation-tuned threshold.")
    return "\n".join(lines)
