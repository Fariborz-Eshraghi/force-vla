"""Re-threshold the slip labels of a T3 dataset in place, from the motion saved with every episode.

Each ``slip_ground_truth.npz`` keeps ``translation_delta_mm`` / ``rotation_delta_deg`` (object-vs-hand
motion over the rolling ``slip_window_s`` window) next to ``slip_binary``, and the collector's label is
exactly ``holding_phase & ((translation_delta_mm > T) | (rotation_delta_deg > R))``. Any threshold can
therefore be applied without re-simulating, and relabelling with the collection-time 12 mm / 10 deg
restores the original labels bit for bit.

Per episode, atomically: ``slip_ground_truth.npz`` gets the new ``slip_binary`` and threshold scalars,
and ``worldmodel_cache.npz`` gets its trimmed ``slip_binary`` copy (every other cached array is carried
over byte-identical, checked by CRC). Re-running with the same thresholds changes nothing.
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .data import CACHE_FILENAME, build_or_update_manifest

GROUND_TRUTH_FILENAME = "slip_ground_truth.npz"
RELABEL_LOG_FILENAME = "slip_relabel_log.json"


def slip_rule(
    holding: np.ndarray,
    translation_delta_mm: np.ndarray,
    rotation_delta_deg: np.ndarray,
    translation_threshold_mm: float,
    rotation_threshold_deg: float,
) -> np.ndarray:
    """Openvla38_T3 Cell P's label: holding phase and motion above either threshold."""
    return np.asarray(holding, dtype=bool) & (
        (np.asarray(translation_delta_mm) > translation_threshold_mm)
        | (np.asarray(rotation_delta_deg) > rotation_threshold_deg)
    )


def _write_temporary(path: Path, arrays: dict, compressed: bool) -> Path:
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:  # a handle, so numpy does not append ".npz"
        (np.savez_compressed if compressed else np.savez)(handle, **arrays)
    return temporary


def _check_only_slip_changed(original: Path, rewritten: Path) -> None:
    with zipfile.ZipFile(original) as before, zipfile.ZipFile(rewritten) as after:
        old = {info.filename: (info.file_size, info.CRC) for info in before.infolist()}
        new = {info.filename: (info.file_size, info.CRC) for info in after.infolist()}
    if old.keys() != new.keys():
        raise RuntimeError(f"{rewritten}: member list changed")
    for name in old:
        if name != "slip_binary.npy" and old[name] != new[name]:
            raise RuntimeError(f"{rewritten}: {name} is not byte-identical to the original")


def relabel_episode(demo_dir: Path, translation_threshold_mm: float, rotation_threshold_deg: float) -> dict:
    demo_dir = Path(demo_dir)
    ground_truth_path = demo_dir / GROUND_TRUTH_FILENAME
    with np.load(ground_truth_path) as archive:
        ground_truth = {key: archive[key] for key in archive.files}
    old_rule = (
        float(ground_truth["slip_translation_threshold_mm"]),
        float(ground_truth["slip_rotation_threshold_deg"]),
    )
    motion = (
        ground_truth["holding_phase"],
        ground_truth["translation_delta_mm"],
        ground_truth["rotation_delta_deg"],
    )
    old_slip = np.asarray(ground_truth["slip_binary"], dtype=bool)
    # The saved motion is the only backup of the old label, so it must reproduce it exactly.
    if not np.array_equal(old_slip, slip_rule(*motion, *old_rule)):
        raise ValueError(f"{demo_dir.name}: slip_binary does not follow its saved rule {old_rule}")
    new_rule = (float(translation_threshold_mm), float(rotation_threshold_deg))
    new_slip = slip_rule(*motion, *new_rule)

    rewrote_ground_truth = old_rule != new_rule or not np.array_equal(old_slip, new_slip)
    if rewrote_ground_truth:
        ground_truth["slip_binary"] = new_slip
        ground_truth["slip_translation_threshold_mm"] = np.float64(new_rule[0])
        ground_truth["slip_rotation_threshold_deg"] = np.float64(new_rule[1])
        os.replace(_write_temporary(ground_truth_path, ground_truth, compressed=False), ground_truth_path)

    cache_path = demo_dir / CACHE_FILENAME
    rewrote_cache = False
    if cache_path.is_file():
        with np.load(cache_path) as archive:  # members load lazily: images stay compressed here
            trimmed = new_slip[int(archive["trim_start_offset"]):]
            if len(trimmed) != len(archive["slip_binary"]):
                raise ValueError(f"{demo_dir.name}: cache and ground truth frame counts disagree")
            rewrote_cache = not np.array_equal(archive["slip_binary"], trimmed)
            cache = {key: archive[key] for key in archive.files} if rewrote_cache else None
        if rewrote_cache:
            cache["slip_binary"] = trimmed
            temporary = _write_temporary(cache_path, cache, compressed=True)
            _check_only_slip_changed(cache_path, temporary)
            with np.load(temporary) as archive:
                if not np.array_equal(archive["slip_binary"], trimmed):
                    raise RuntimeError(f"{temporary}: slip_binary did not round-trip")
            os.replace(temporary, cache_path)

    return {
        "demo": demo_dir.name,
        "old_rule": old_rule,
        "holding_frames": int(np.asarray(motion[0], dtype=bool).sum()),
        "old_slip_frames": int(old_slip.sum()),
        "new_slip_frames": int(new_slip.sum()),
        "rewrote_ground_truth": rewrote_ground_truth,
        "rewrote_cache": rewrote_cache,
    }


def relabel_dataset(
    dataset_dir: Path,
    translation_threshold_mm: float,
    rotation_threshold_deg: float,
    workers: int = 12,
    progress_every: int = 250,
) -> dict:
    """Relabel every episode in parallel, refresh the manifest's label statistics, and log it."""
    dataset_dir = Path(dataset_dir)
    demo_dirs = [
        path
        for path in sorted(dataset_dir.glob("demo_*")) + sorted(dataset_dir.glob("dropo_demo_*"))
        if (path / GROUND_TRUTH_FILENAME).is_file()
    ]
    started = time.time()
    results, errors = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(relabel_episode, path, translation_threshold_mm, rotation_threshold_deg): path
            for path in demo_dirs
        }
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                results.append(future.result())
            except Exception as error:  # finish the rest; every episode is atomic and re-runnable
                errors.append((futures[future].name, repr(error)))
            if done % progress_every == 0 or done == len(futures):
                print(f"relabelled {done}/{len(futures)} episodes in {time.time() - started:.0f}s",
                      flush=True)
    if errors:
        raise RuntimeError(f"Relabel failed for {len(errors)} episodes (re-run to retry): {errors[:10]}")

    manifest = build_or_update_manifest(dataset_dir)  # sealed val/test kept; label stats refreshed
    summary = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "translation_threshold_mm": float(translation_threshold_mm),
        "rotation_threshold_deg": float(rotation_threshold_deg),
        "previous_rules": {
            f"{rule[0]:g} mm / {rule[1]:g} deg": count
            for rule, count in Counter(result["old_rule"] for result in results).items()
        },
        "episodes": len(results),
        "holding_frames": sum(result["holding_frames"] for result in results),
        "slip_binary_frames_before": sum(result["old_slip_frames"] for result in results),
        "slip_binary_frames_after": sum(result["new_slip_frames"] for result in results),
        "ground_truth_files_rewritten": sum(result["rewrote_ground_truth"] for result in results),
        "cache_files_rewritten": sum(result["rewrote_cache"] for result in results),
        "seconds": round(time.time() - started, 1),
        "train_slip_tag_frames": manifest["stats"]["train"]["slip_positive"],
        "train_slip_tag_events": manifest["stats"]["train"]["slip_events"],
    }
    log_path = dataset_dir / RELABEL_LOG_FILENAME
    log = json.loads(log_path.read_text()) if log_path.is_file() else []
    log_path.write_text(json.dumps(log + [summary], indent=2))
    return summary
