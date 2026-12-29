#!/usr/bin/env python3
"""Run the Openvla38 T3 dual-sensor DROPO augmentation for nine hours.

The notebook remains the source of truth.  This launcher executes only the
documented prerequisite cells, builds Cell P's scene without starting the
OpenVLA worker, and then runs Cell P5 with a nine-hour collection budget.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))  # find the project folder
from paths import DATA_DIR, RESULTS_DIR, PROJECT_DIR  # noqa: E402

import csv
import fcntl
import json
import os
import sys
import time
from pathlib import Path


NOTEBOOK_PATH = PROJECT_DIR / "Openvla38_T3.ipynb"
DATASET_DIR = DATA_DIR / "T3" / "baseline"
LOCK_PATH = RESULTS_DIR / "logs/.run_dropo_9h.lock"

# Notebook indices for: Cell 2, A, B, C, F, M, P0, P, and P5.
SETUP_CELL_INDICES = (2, 14, 15, 16, 20, 29, 35, 36)
AUGMENT_CELL_INDEX = 40


def execute_cell(cells: list[dict], index: int, namespace: dict, source: str | None = None) -> None:
    code = source if source is not None else "".join(cells[index].get("source", []))
    print(f"\nRUNNER_CELL_START index={index} time={time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    exec(compile(code, f"{NOTEBOOK_PATH.name}:cell_{index}", "exec"), namespace)
    print(f"RUNNER_CELL_DONE index={index} time={time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


def existing_attempt_rows() -> int:
    results_path = DATASET_DIR / "results_dropo.csv"
    if not results_path.is_file():
        return 0
    with results_path.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main() -> None:
    os.chdir(PROJECT_DIR)
    lock_handle = LOCK_PATH.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another augmentation launcher holds {LOCK_PATH}")
    lock_handle.write(str(os.getpid()))
    lock_handle.flush()

    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    namespace = {
        "__name__": "__main__",
        "__file__": str(NOTEBOOK_PATH),
    }

    print(f"RUNNER_PID={os.getpid()}", flush=True)
    print(f"RUNNER_PROJECT={PROJECT_DIR}", flush=True)
    print(f"RUNNER_DATASET={DATASET_DIR}", flush=True)
    print(f"RUNNER_INITIAL_REAL_DEMOS={len(list(DATASET_DIR.glob('demo_*')))}", flush=True)
    print(f"RUNNER_INITIAL_DROPO_DEMOS={len(list(DATASET_DIR.glob('dropo_demo_*')))}", flush=True)

    for index in SETUP_CELL_INDICES:
        source = "".join(cells[index].get("source", []))
        if index == 36:
            old = "RUN_CLOSED_LOOP_ROLLOUTS = True"
            if source.count(old) != 1:
                raise RuntimeError(f"Expected one {old!r} assignment in Cell P")
            source = source.replace(old, "RUN_CLOSED_LOOP_ROLLOUTS = False", 1)
        execute_cell(cells, index, namespace, source)

    # Cell P deliberately does not create/bind a run directory when executed
    # in scene-only mode, while P5 requires the persistent dataset location.
    namespace["run_dir"] = DATASET_DIR
    print(f"RUNNER_BOUND_RUN_DIR={DATASET_DIR}", flush=True)

    source = "".join(cells[AUGMENT_CELL_INDEX].get("source", []))
    prior_attempts = existing_attempt_rows()
    session_seed_offset = 1_000_003 + prior_attempts
    replacements = {
        "DROPO_TIME_BUDGET_S = 3600.0": "DROPO_TIME_BUDGET_S = 9 * 3600.0",
        "DROPO_TARGET_DEMOS = 700": "DROPO_TARGET_DEMOS = 100000",
        "DROPO_SEED_ORDER_SEED = 1234": f"DROPO_SEED_ORDER_SEED = {1234 + session_seed_offset}",
        "DROPO_RANDOMIZATION_SEED = 4242": f"DROPO_RANDOMIZATION_SEED = {4242 + session_seed_offset}",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError(f"Expected one {old!r} assignment in Cell P5")
        source = source.replace(old, new, 1)

    print(f"RUNNER_PRIOR_DROPO_ATTEMPTS={prior_attempts}", flush=True)
    print(f"RUNNER_SESSION_SEED_OFFSET={session_seed_offset}", flush=True)
    print("RUNNER_COLLECTION_BUDGET_HOURS=9", flush=True)
    execute_cell(cells, AUGMENT_CELL_INDEX, namespace, source)

    print(f"RUNNER_FINAL_REAL_DEMOS={len(list(DATASET_DIR.glob('demo_*')))}", flush=True)
    print(f"RUNNER_FINAL_DROPO_DEMOS={len(list(DATASET_DIR.glob('dropo_demo_*')))}", flush=True)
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
