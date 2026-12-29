#!/usr/bin/env python3
"""Append the Contact-Aware Safety Filter demo cells to the end of Openvla38_T3.ipynb.

Purely additive: appends one markdown + one code cell after the notebook's current last
cell (Cell D1). Does not touch any existing cell -- verified below by comparing every
existing cell's source before and after. Mirrors this project's own convention for
notebook-mutation scripts (see update_openvla23_oft_notebook.py,
update_openvla16_multiview_notebook.py): read with nbformat, back up, validate, write,
then re-read and assert nothing unrelated changed.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import nbformat

NOTEBOOK = Path(__file__).resolve().parent / "Openvla38_T3.ipynb"
BACKUP = NOTEBOOK.with_name(NOTEBOOK.name + ".pre_safety_filter_cells_backup")

MARKDOWN_CELL = """## Contact-Aware Safety Filter (risk correction + action smoothing)

The block between the slow OpenVLA-OFT policy's candidate action (`predict_action_chunk` /
`select_controller_action` in Cell P above) and the rest of the execution stack, per the
PR-TactileVLA architecture diagram. Implemented in `contact_world_model/safety_filter.py`
(design rationale and literature in its module docstring):

- **`ContactForecaster`** streams the live dual-GelSight/FOTS tactile frames through the
  trained Contact World Model (OpenVLA41_WorldModel.ipynb Section 4; `small_cnn` backbone +
  causal TCN, checkpoint `world_model_runs/v3/small_cnn_t4_slip2mm_earlystop/tcn_best.pt` --
  held-out test: slip F1 0.952, object-lost F1 0.917) and returns one **contact forecast**
  per tick: slip probability, slip magnitude, per-finger force, object-lost probability.
- **`ContactAwareSafetyFilter`** is a rule-based risk-tiering + smoothing filter (no
  training -- every signal it consumes is already produced by the trained model above; see
  the module docstring for why and for the literature the rules follow) that turns one
  forecast + one candidate action into a corrected "nominal target": it stops translating
  and biases the gripper closed once slip risk crosses a checkpoint-calibrated threshold,
  freezes entirely on a detected object-lost event, and smooths every action with a
  risk-adaptive exponential filter -- generalizing the `CARRY_FILTER_ALPHA` /
  `capped_grip_fraction` heuristics `adapt_openvla_action` above already hand-codes for the
  "carrying" phase into one tactile-risk-aware rule that runs in every phase.

**The cell below only demonstrates the block on already-logged T3 data -- it does not
modify Cell P.** The one-line integration point, when you're ready to wire it into the live
rollout, is right after `select_controller_action` returns the raw horizon-0 action:

```python
action, horizon_idx, raw_gripper = select_controller_action(action_chunk)
action, safety_report = SAFETY_FILTER.filter(action, CONTACT_FORECASTER.forecast(), CONTROLLER_STATE["mode"])
raw, clipped, qpos_target, ... = adapt_openvla_action(action)
```

with `CONTACT_FORECASTER.push_frame(...)` called once per control step from whatever
already reads each FOTS sensor's current `tactile_rgb`/`marker_flow` frame plus the current
gripper opening, and `CONTACT_FORECASTER.reset()` / `SAFETY_FILTER.reset()` called at the
start of every rollout.

How to calibrate (not train) its thresholds/gains for your own runs, and the optional
learned-critic upgrade path if a rule-based filter ever stops being enough, are documented
at the bottom of `contact_world_model/safety_filter.py`."""

CODE_CELL = '''# Cell Q: Contact-Aware Safety Filter -- load the trained Contact World Model checkpoint,
# build the rule-based filter, and self-test both against one real logged T3 demo.
# Standalone and read-only: doesn't touch Cell P or any file under T3/. Safe to re-run.
from pathlib import Path

import numpy as np

from contact_world_model.data import derive_targets, load_manifest
from contact_world_model.samples import choose_samples
from contact_world_model.safety_filter import (
    ContactAwareSafetyFilter, ContactForecaster, SafetyFilterConfig,
)

PROJECT_ROOT = Path.cwd()
DATASET_DIR = PROJECT_ROOT / "T3" / "baseline"
SAFETY_FILTER_CHECKPOINT = (
    PROJECT_ROOT / "world_model_runs" / "v3" / "small_cnn_t4_slip2mm_earlystop" / "tcn_best.pt"
)

# --- Build the two pieces of the block ----------------------------------------------------
CONTACT_FORECASTER = ContactForecaster(SAFETY_FILTER_CHECKPOINT)
# Seeds slip/lost thresholds from this checkpoint's own validation-tuned values (Level 0
# calibration -- see the bottom of safety_filter.py) instead of picking new ones by hand.
SAFETY_FILTER_CONFIG = SafetyFilterConfig.from_checkpoint(SAFETY_FILTER_CHECKPOINT.parent)
SAFETY_FILTER = ContactAwareSafetyFilter(SAFETY_FILTER_CONFIG)
print(f"Loaded {SAFETY_FILTER_CHECKPOINT.name}: window_len={CONTACT_FORECASTER.window_len}, "
      f"warmup_frames={CONTACT_FORECASTER.warmup_frames}, device={CONTACT_FORECASTER.device}")
print(f"Calibrated from checkpoint: slip_enter_elevated={SAFETY_FILTER_CONFIG.slip_enter_elevated}, "
      f"slip_exit={SAFETY_FILTER_CONFIG.slip_exit}, lost_enter={SAFETY_FILTER_CONFIG.lost_enter}")

# --- Self-test: stream one real, slip-tagged demo through both pieces ---------------------
manifest = load_manifest(DATASET_DIR)
sample_demos = choose_samples(DATASET_DIR, manifest, per_source=3, with_slip=2, seed=0)
demo_name = sample_demos["original"][0]
with np.load(DATASET_DIR / demo_name / "worldmodel_cache.npz") as archive:
    data = {key: archive[key] for key in archive.files}
targets = derive_targets(data)
n_frames = len(data["right_rgb"])
print(f"\\nSelf-test demo: {demo_name} ({n_frames} frames, "
      f"{int(targets['slip'].sum())} true slip frames, {int(targets['object_lost'].sum())} true lost frames)")

CONTACT_FORECASTER.reset()
SAFETY_FILTER.reset()
# Illustrative only -- NOT a real policy action. Cell P supplies the real one at the
# integration point described in the markdown cell above.
probe_action = np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05])

slip_prob = np.zeros(n_frames)
lost_prob = np.zeros(n_frames)
tiers = []
force_spikes = 0
ratchet_ticks = 0
min_translation_scale = 1.0
for t in range(n_frames):
    CONTACT_FORECASTER.push_frame(
        data["right_rgb"][t], data["left_rgb"][t],
        data["right_marker_flow"][t], data["left_marker_flow"][t],
        float(data["gripper_opening_m"][t]),
    )
    forecast = CONTACT_FORECASTER.forecast()
    mode = str(data["controller_phase"][t])  # same mode vocabulary as CONTROLLER_STATE["mode"] in Cell P
    _, info = SAFETY_FILTER.filter(probe_action, forecast, mode)
    slip_prob[t] = forecast["slip_prob"]
    lost_prob[t] = forecast["lost_prob"]
    tiers.append(info["risk"].tier)
    force_spikes += info["risk"].force_spike
    ratchet_ticks += info["gripper_ratchet_applied"]
    min_translation_scale = min(min_translation_scale, info["translation_scale"])

# Frame-level slip agreement on this one demo, at the same threshold the filter itself
# uses -- directly comparable to Cell 13's held-out F1 (0.952, whole sealed test split).
pred_slip = slip_prob >= SAFETY_FILTER_CONFIG.slip_enter_elevated
tp = int(np.sum(pred_slip & targets["slip"])); fp = int(np.sum(pred_slip & ~targets["slip"]))
fn = int(np.sum(~pred_slip & targets["slip"]))
precision = tp / max(1, tp + fp)
recall = tp / max(1, tp + fn)
f1 = 2 * precision * recall / max(1e-9, precision + recall)
print(f"\\nThis demo -- slip: precision={precision:.3f} recall={recall:.3f} f1={f1:.3f} "
      f"(tp={tp} fp={fp} fn={fn})")

true_onsets = np.flatnonzero(np.diff(targets["slip"].astype(int)) == 1) + 1
pred_onsets = np.flatnonzero(np.diff(pred_slip.astype(int)) == 1) + 1
if len(true_onsets) and len(pred_onsets):
    lead = [int(pred_onsets[np.argmin(np.abs(pred_onsets - t0))] - t0) for t0 in true_onsets]
    print(f"Slip-onset timing (predicted frame - true frame, negative = filter led): {lead}")

tier_counts = {tier: tiers.count(tier) for tier in ("nominal", "elevated", "critical")}
print(f"\\nRisk tiers over the episode: {tier_counts} (of {n_frames} ticks)")
print(f"Force spikes flagged: {force_spikes} ticks | gripper ratchet engaged: {ratchet_ticks} ticks | "
      f"min translation_scale applied: {min_translation_scale:.2f}")
print("\\nOPENVLA38_T3_SAFETY_FILTER_SELFTEST_OK")
'''


def cell_digest(cell) -> str:
    return hashlib.sha256(cell.source.encode("utf-8")).hexdigest()


def main() -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    original_count = len(notebook.cells)
    preserved_digests = [cell_digest(cell) for cell in notebook.cells]

    if not BACKUP.exists():
        shutil.copy2(NOTEBOOK, BACKUP)

    notebook.cells.append(nbformat.v4.new_markdown_cell(MARKDOWN_CELL))
    notebook.cells.append(nbformat.v4.new_code_cell(CODE_CELL))

    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)

    updated = nbformat.read(NOTEBOOK, as_version=4)
    if [cell_digest(cell) for cell in updated.cells[:original_count]] != preserved_digests:
        raise AssertionError("An existing cell changed -- aborting, restore from backup")
    if len(updated.cells) != original_count + 2:
        raise AssertionError(f"Expected {original_count + 2} cells, got {len(updated.cells)}")
    print("Updated:", NOTEBOOK)
    print("Backup:", BACKUP)
    print("Cells:", original_count, "->", len(updated.cells))
    print("OPENVLA38_T3_SAFETY_FILTER_CELLS_APPENDED")


if __name__ == "__main__":
    main()
