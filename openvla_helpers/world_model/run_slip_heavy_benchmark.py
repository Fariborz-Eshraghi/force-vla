#!/usr/bin/env python3
"""Collect and evaluate the dedicated OpenVLA-D3 slip-heavy benchmark.

The 20-demo smoke set is always audited first.  Collection expands to 200 demos only when the
smoke gate contains enough in-contact, non-drop-linked slip events.  Progress and state are
written under ``world_model_runs/slip_heavy_benchmark`` so the job is safe to leave unattended.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))  # find the project folder
from paths import DATA_DIR, RESULTS_DIR, PROJECT_DIR  # noqa: E402

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from contact_world_model.slip_benchmark import (
    audit_slip_heavy_set,
    benchmark_episode_dirs,
    build_benchmark_caches,
    evaluate_checkpoints,
)


ROOT = PROJECT_DIR
SOURCE_NOTEBOOK = PROJECT_DIR / "Openvla38_T3.ipynb"
DATASET_DIR = DATA_DIR / "T3" / "slip_heavy_test"
RUN_DIR = RESULTS_DIR / "world_model_runs" / "slip_heavy_benchmark"
STATUS_PATH = RUN_DIR / "status.json"


def write_status(stage: str, **extra) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "updated_unix_s": time.time(), **extra}
    STATUS_PATH.write_text(json.dumps(payload, indent=2))
    print("STATUS", json.dumps(payload, sort_keys=True), flush=True)


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected one collector source match, found {count}: {old!r}")
    return source.replace(old, new, 1)


def notebook_cell(notebook: dict, index: int) -> str:
    cell = notebook["cells"][index]
    if cell["cell_type"] != "code":
        raise TypeError(f"Notebook cell {index} is not code")
    return "".join(cell.get("source", []))


def build_collector_script(target_demos: int, max_attempts: int, seed: int, destination: Path) -> None:
    """Extract the already-tested T3 scene/controller and apply benchmark-only knobs."""
    notebook = json.loads(SOURCE_NOTEBOOK.read_text())
    preamble = f'''# Generated from {SOURCE_NOTEBOOK.name}; do not edit by hand.
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OPENVLA_PROJECT_DIR", {str(ROOT)!r})
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.chdir({str(ROOT)!r})
sys.path.insert(0, {str(ROOT)!r})

def pip_install(args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", *args])

'''
    # Minimal dependency chain for the self-contained Cell P.  In particular, Cell 1 is not used:
    # it contains an unrelated GitHub sync side effect.
    selected = [2, 3, 4, 14, 15, 16, 20, 29, 30, 35, 36]
    source = preamble + "\n\n".join(notebook_cell(notebook, index) for index in selected)
    replacements = [
        ("N_ROLLOUTS = 800", f"N_ROLLOUTS = {int(max_attempts)}"),
        ("ROLLOUT_SEED = 7", f"ROLLOUT_SEED = {int(seed)}"),
        ('EXPERIMENT_CONDITION = "baseline"', 'EXPERIMENT_CONDITION = "slip_heavy_test"'),
        ("DATASET_TARGET_DEMOS = 900", f"DATASET_TARGET_DEMOS = {int(target_demos)}"),
        ("SLIP_TORSIONAL_FRICTION_RANGE = (0.02, 0.10)", "SLIP_TORSIONAL_FRICTION_RANGE = (0.05, 0.08)"),
        ("SLIP_CUBE_MASS_SCALE_RANGE = (1.0, 2.0)", "SLIP_CUBE_MASS_SCALE_RANGE = (1.00, 1.50)"),
        ("SLIP_GRIP_LOCK_EXTRA_MARGIN_RANGE = (-0.01, 0.05)", "SLIP_GRIP_LOCK_EXTRA_MARGIN_RANGE = (0.02, 0.05)"),
        ("SLIP_PERTURBATION_PROBABILITY = 0.35", "SLIP_PERTURBATION_PROBABILITY = 1.0"),
        ("SLIP_PERTURBATION_FORCE_RANGE_N = (3.0, 12.0)", "SLIP_PERTURBATION_FORCE_RANGE_N = (3.0, 7.0)"),
        ("SLIP_PERTURBATION_DURATION_S = 0.15", "SLIP_PERTURBATION_DURATION_S = 0.10"),
        ('"active_until_s": None,\n                "delay_s":', '"active_until_s": None,\n                "trigger_time_s": None,\n                "delay_s":'),
        (
            'perturbation_state["active_until_s"] = data.time + SLIP_PERTURBATION_DURATION_S\n            perturbation_state["triggered"] = True',
            'perturbation_state["active_until_s"] = data.time + SLIP_PERTURBATION_DURATION_S\n            perturbation_state["trigger_time_s"] = float(data.time)\n            perturbation_state["triggered"] = True',
        ),
        (
            'elif data.time - perturbation_state["phase_entry_time_s"] >= perturbation_state["delay_s"]:',
            'elif (\n            data.time - perturbation_state["phase_entry_time_s"] >= perturbation_state["delay_s"]\n            and (_finger_normal_force_n(GELSIGHT_GEL_PAD_GEOM_ID_RIGHT) > 0.0\n                 or _finger_normal_force_n(GELSIGHT_GEL_PAD_GEOM_ID_LEFT) > 0.0)\n        ):',
        ),
        ('"delay_s": float(rng.uniform(0.2, 1.5)),', '"delay_s": float(rng.uniform(0.1, 0.5)),'),
        (
            'payload = {\n                "checkpoint": str(checkpoint_dir),',
            'payload = {\n                "slip_heavy_intervention": {\n                    "triggered": bool(perturbation_state["triggered"]),\n                    "trigger_time_s": perturbation_state["trigger_time_s"],\n                    "active_until_s": perturbation_state["active_until_s"],\n                    "delay_s": float(perturbation_state["delay_s"]),\n                    "force_vec_n": perturbation_state["force_vec"].astype(float).tolist(),\n                    "force_magnitude_n": float(np.linalg.norm(perturbation_state["force_vec"])),\n                    "duration_s": float(SLIP_PERTURBATION_DURATION_S),\n                    "torsional_friction": float(_torsional_friction),\n                    "cube_mass_scale": float(_cube_mass_scale),\n                },\n                "checkpoint": str(checkpoint_dir),',
        ),
        (
            '            _ground_truth_summary = tactile_outputs.get("ground_truth", {})',
            '            if is_dataset_demo and not perturbation_state["triggered"]:\n                is_dataset_demo = False\n                disqualified_reason = "scheduled_push_did_not_trigger"\n            _ground_truth_summary = tactile_outputs.get("ground_truth", {})',
        ),
    ]
    for old, new in replacements:
        source = replace_once(source, old, new)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source)


def run_collector(target: int, attempts: int, seed: int, tag: str) -> None:
    current = len(benchmark_episode_dirs(DATASET_DIR))
    if current >= target:
        print(f"collector {tag}: already have {current}/{target} demos; skipping", flush=True)
        return
    # A resumed collection must not replay the same deterministic seed and duplicate its first
    # rollouts. Offset by the number already retained; the seed is also recorded in the generated
    # collector source and each rollout keeps its complete intervention parameters.
    effective_seed = int(seed) + current
    script_path = RUN_DIR / f"collector_{tag}.py"
    log_path = RUN_DIR / f"collector_{tag}.log"
    build_collector_script(target, attempts, effective_seed, script_path)
    python = Path("/home/fariborz/miniforge3/envs/openvla/bin/python")
    if not python.is_file():
        python = Path(sys.executable)
    write_status(f"collect_{tag}", target=target, existing=current, log=str(log_path))
    env = os.environ.copy()
    env["OPENVLA_PROJECT_DIR"] = str(ROOT)
    with open(log_path, "a", buffering=1) as log:
        result = subprocess.run(
            [str(python), "-u", str(script_path)], cwd=ROOT, env=env,
            stdout=log, stderr=subprocess.STDOUT,
        )
    if result.returncode != 0:
        raise RuntimeError(f"Collector {tag} failed ({result.returncode}); see {log_path}")
    current = len(benchmark_episode_dirs(DATASET_DIR))
    if current < target:
        raise RuntimeError(f"Collector {tag} stopped at {current}/{target}; see {log_path}")


def validation_thresholds() -> dict[str, float]:
    reports = {
        "new_cnn": RESULTS_DIR / "world_model_runs/v3/model_assessment_2mm/new_cnn_T4_20ep_best_heldout_metrics.json",
        "old_cnn": RESULTS_DIR / "world_model_runs/v3/model_assessment_2mm/previous_cnn_12ep_last_heldout_metrics.json",
        "sparsh": RESULTS_DIR / "world_model_runs/v3/model_assessment_2mm/sparsh_8ep_best_heldout_metrics.json",
    }
    thresholds = {}
    for name, path in reports.items():
        payload = json.loads(path.read_text())
        thresholds[name] = float(payload["thresholds"]["slip"])
    return thresholds


def evaluate(tag: str) -> dict:
    checkpoints = {
        "new_cnn": RESULTS_DIR / "world_model_runs/v3/small_cnn_t4_slip2mm_earlystop/tcn_best.pt",
        "old_cnn": RESULTS_DIR / "world_model_runs/v2/small_cnn/tcn.pt",
        "sparsh": RESULTS_DIR / "world_model_runs/v2/sparsh/tcn_best.pt",
    }
    write_status(f"evaluate_{tag}", episodes=len(benchmark_episode_dirs(DATASET_DIR)))
    return evaluate_checkpoints(
        checkpoints,
        validation_thresholds(),
        DATASET_DIR,
        RUN_DIR / f"{tag}_metrics.json",
        device="cuda",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only", action="store_true", help="stop after the audited 20-demo test")
    parser.add_argument(
        "--evaluate-existing",
        action="store_true",
        help="evaluate every currently retained demo without collecting more",
    )
    args = parser.parse_args()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if args.evaluate_existing:
            write_status("cache_available", episodes=len(benchmark_episode_dirs(DATASET_DIR)))
            build_benchmark_caches(DATASET_DIR)
            available_audit = audit_slip_heavy_set(DATASET_DIR)
            (RUN_DIR / "available_audit.json").write_text(json.dumps(available_audit, indent=2))
            available_report = evaluate("available")
            write_status(
                "available_evaluation_complete",
                episodes=len(benchmark_episode_dirs(DATASET_DIR)),
                audit=available_audit,
                metrics=str(RUN_DIR / "available_metrics.json"),
                models=list(available_report["models"]),
            )
            return
        run_collector(target=20, attempts=200, seed=424240, tag="smoke")
        write_status("cache_smoke")
        build_benchmark_caches(DATASET_DIR)
        audit = audit_slip_heavy_set(DATASET_DIR)
        (RUN_DIR / "smoke_audit.json").write_text(json.dumps(audit, indent=2))
        evaluate("smoke")
        if not audit["passed"]:
            write_status("smoke_gate_failed", audit=audit)
            raise RuntimeError("Smoke gate failed: pushes did not produce enough non-drop in-contact slip")
        if args.smoke_only:
            write_status("smoke_complete", audit=audit)
            return

        run_collector(target=200, attempts=600, seed=424241, tag="full")
        write_status("cache_full")
        build_benchmark_caches(DATASET_DIR)
        final_audit = audit_slip_heavy_set(DATASET_DIR)
        (RUN_DIR / "full_audit.json").write_text(json.dumps(final_audit, indent=2))
        final_report = evaluate("full")
        write_status(
            "complete",
            episodes=len(benchmark_episode_dirs(DATASET_DIR)),
            audit=final_audit,
            metrics=str(RUN_DIR / "full_metrics.json"),
            models=list(final_report["models"]),
        )
    except Exception as error:
        write_status("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
