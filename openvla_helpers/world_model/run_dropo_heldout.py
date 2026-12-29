#!/usr/bin/env python3
"""Grow the Contact World Model's validation/test splits to HELDOUT_FRACTION each with DROPO
replays of their own sealed seed demos.

Same generator as every other T3 DROPO episode: this executes Openvla38_T3.ipynb's own setup
cells and Cell P5 headless (exactly like run_dropo_9h.py), with three patches to Cell P5:
  * seeds are restricted to one held-out split's sealed real demos, so a new replay can only
    ever join that split (contact_world_model.data._split_by_family) and never leaks into train;
  * the stopping target is that split's shortfall, computed from what is already on disk, so
    an interrupted run resumes instead of overshooting;
  * fresh seed-order / randomization seeds (distinct from every earlier session).

Not run from OpenVLA45's own scene: OpenVLA45 Cell 9 deliberately differs from the Cell P that
generated T3 (perturbations disabled and a contact-gated `holding_phase`, both 2026-10-04), so
replays made there would carry different labels than the rest of the corpus.

Usage:  python run_dropo_heldout.py [--dataset-dir T3/baseline] [--dry-run] [--max-new N]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))  # find the project folder
from paths import DATA_DIR, RESULTS_DIR, PROJECT_DIR  # noqa: E402

import argparse
import csv
import fcntl
import json
import math
import os
import sys
import time
from pathlib import Path


NOTEBOOK_PATH = PROJECT_DIR / "Openvla38_T3.ipynb"
LOCK_PATH = RESULTS_DIR / "logs/.run_dropo_heldout.lock"

# Openvla38_T3.ipynb indices for: Cell 2, A, B, C, F, M, P0, P (setup) and P5 (DROPO replay).
SETUP_CELL_INDICES = (2, 14, 15, 16, 20, 29, 35, 36)
AUGMENT_CELL_INDEX = 40
EXPECTED_CELL_HEADERS = {
    2: "# Cell 2:", 14: "# Cell A:", 15: "# Cell B:", 16: "# Cell C:", 20: "# Cell F:",
    29: "# Cell M:", 35: "# Cell P0:", 36: "# Cell P:", 40: "# Cell P5:",
}

sys.path.insert(0, str(PROJECT_DIR))
from contact_world_model.data import (  # noqa: E402
    HELDOUT_FRACTION, MANIFEST_FILENAME, _dropo_seed, sealed_seeds,
)


def heldout_shortfall(dataset_dir: Path) -> dict:
    """Episodes on disk per family split, and how many new replays each held-out split needs so
    that validation and test are each >= HELDOUT_FRACTION of every episode, train unchanged."""
    manifest = json.loads((dataset_dir / MANIFEST_FILENAME).read_text())
    seeds = sealed_seeds(manifest)
    counts = {"train": 0, "val": 0, "test": 0}
    dropo_total = 0
    for demo_dir in sorted(dataset_dir.glob("demo_*")) + sorted(dataset_dir.glob("dropo_demo_*")):
        if not (demo_dir / "closed_loop_log.json").is_file():
            continue
        is_dropo = demo_dir.name.startswith("dropo_demo_")
        dropo_total += is_dropo
        family = _dropo_seed(dataset_dir, demo_dir.name) if is_dropo else demo_dir.name
        split = "val" if family in seeds["val"] else "test" if family in seeds["test"] else "train"
        counts[split] += 1
    # Equal-sized val/test of n each: n >= f * (train + 2n)  <=>  n >= f * train / (1 - 2f).
    target = math.ceil(HELDOUT_FRACTION * counts["train"] / (1.0 - 2.0 * HELDOUT_FRACTION))
    return {
        "counts": counts,
        "dropo_on_disk": dropo_total,
        "target_per_heldout_split": target,
        "needed": {split: max(0, target - counts[split]) for split in ("val", "test")},
        "seeds": {split: sorted(names) for split, names in seeds.items()},
    }


def execute_cell(cells: list[dict], index: int, namespace: dict, source: str | None = None) -> None:
    code = source if source is not None else "".join(cells[index].get("source", []))
    print(f"\nRUNNER_CELL_START index={index} time={time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    exec(compile(code, f"{NOTEBOOK_PATH.name}:cell_{index}", "exec"), namespace)
    print(f"RUNNER_CELL_DONE index={index} time={time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


def patch_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one {old!r} in Cell P5")
    return source.replace(old, new, 1)


def existing_attempt_rows(dataset_dir: Path) -> int:
    results_path = dataset_dir / "results_dropo.csv"
    if not results_path.is_file():
        return 0
    with results_path.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset-dir", type=Path, default=DATA_DIR / "T3" / "baseline")
    parser.add_argument("--dry-run", action="store_true", help="only print the shortfall")
    parser.add_argument("--max-new", type=int, default=None, help="cap new replays per split (smoke test)")
    parser.add_argument("--time-budget-hours", type=float, default=6.0, help="per held-out split")
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.resolve()

    plan = heldout_shortfall(dataset_dir)
    print(f"RUNNER_DATASET={dataset_dir}", flush=True)
    print(
        "RUNNER_PLAN="
        + json.dumps({k: plan[k] for k in ("counts", "dropo_on_disk", "target_per_heldout_split", "needed")}),
        flush=True,
    )
    needed = dict(plan["needed"])
    if args.max_new is not None:
        needed = {split: min(n, args.max_new) for split, n in needed.items()}
    if args.dry_run or not any(needed.values()):
        print("RUNNER_NOTHING_TO_DO" if not any(needed.values()) else "RUNNER_DRY_RUN", flush=True)
        return

    os.chdir(PROJECT_DIR)
    lock_handle = LOCK_PATH.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another held-out DROPO launcher holds {LOCK_PATH}")
    lock_handle.write(str(os.getpid()))
    lock_handle.flush()

    cells = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))["cells"]
    for index, header in EXPECTED_CELL_HEADERS.items():
        if not "".join(cells[index]["source"]).startswith(header):
            raise RuntimeError(f"{NOTEBOOK_PATH.name} cell {index} is not {header!r}; indices moved")
    namespace = {"__name__": "__main__", "__file__": str(NOTEBOOK_PATH)}
    print(f"RUNNER_PID={os.getpid()}", flush=True)

    for index in SETUP_CELL_INDICES:
        source = "".join(cells[index].get("source", []))
        if index == 36:
            source = patch_once(source, "RUN_CLOSED_LOOP_ROLLOUTS = True", "RUN_CLOSED_LOOP_ROLLOUTS = False")
        execute_cell(cells, index, namespace, source)
    namespace["run_dir"] = dataset_dir  # P5 writes dropo_demo_* and results_dropo.csv here

    p5 = "".join(cells[AUGMENT_CELL_INDEX].get("source", []))
    for split_index, split in enumerate(("val", "test")):
        if not needed[split]:
            print(f"RUNNER_SPLIT_SKIP split={split}: already at target", flush=True)
            continue
        dropo_now = len(list(dataset_dir.glob("dropo_demo_*")))
        offset = 2_000_003 + existing_attempt_rows(dataset_dir) + 1000 * split_index
        namespace["HELDOUT_SEED_FILTER"] = set(plan["seeds"][split])
        source = p5
        source = patch_once(source, "DROPO_TIME_BUDGET_S = 3600.0",
                            f"DROPO_TIME_BUDGET_S = {args.time_budget_hours * 3600.0}")
        source = patch_once(source, "DROPO_TARGET_DEMOS = 700", f"DROPO_TARGET_DEMOS = {dropo_now + needed[split]}")
        source = patch_once(source, "DROPO_SEED_ORDER_SEED = 1234", f"DROPO_SEED_ORDER_SEED = {1234 + offset}")
        source = patch_once(source, "DROPO_RANDOMIZATION_SEED = 4242", f"DROPO_RANDOMIZATION_SEED = {4242 + offset}")
        source = patch_once(
            source,
            '    assert _seed_demo_dirs, f"No demo_* folders',
            "    _seed_demo_dirs = [p for p in _seed_demo_dirs if p.name in HELDOUT_SEED_FILTER]\n"
            '    assert _seed_demo_dirs, f"No demo_* folders',
        )
        print(
            f"RUNNER_SPLIT_START split={split} seeds={len(namespace['HELDOUT_SEED_FILTER'])} "
            f"new_replays={needed[split]} dropo_target={dropo_now + needed[split]} seed_offset={offset}",
            flush=True,
        )
        execute_cell(cells, AUGMENT_CELL_INDEX, namespace, source)

    final = heldout_shortfall(dataset_dir)
    print("RUNNER_FINAL=" + json.dumps({k: final[k] for k in ("counts", "target_per_heldout_split", "needed")}), flush=True)
    print(f"RUNNER_COMPLETE time={time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
