import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))  # find the project folder
from paths import OLD_VERSIONS_RESULTS_DIR, HELPERS_DIR, MODELS_DIR  # noqa: E402
# Cell L2: Visually inspect the 20,000-step model on held-out test episodes.
# This is teacher-forced: each prediction sees the recorded expert image at that step.

from datetime import datetime
from pathlib import Path
import json
import os
import subprocess

from IPython.display import Image as NotebookImage
from IPython.display import Video, display


# ----- Change only these knobs when you want a larger evaluation -----
TEST_EPISODE_INDICES = [0]  # Start with one episode; later try [0, 1, 2].
MAX_STEPS_PER_EPISODE = None  # None means all 86 frames. Use 5 only for a quick smoke test.
TEST_VIDEO_FPS = 10
DISPLAY_VIDEO_INLINE = True


# Explicitly select the complete merged 20,000-step third-person checkpoint.
L2_CHECKPOINT_DIR = Path(
    MODELS_DIR / "openvla_lora_runs/"
    "openvla-7b+panda_pickplace_sim+b16+lr-0.0005+lora-r16+dropout-0.0--third-person-20000-steps-v1"
)
L2_EVALUATOR = HELPERS_DIR / "d1_d2_lora/openvla_heldout_visual_eval.py"


# Cell F defines these values and the environment helper.
required_globals = [
    "OPENVLA_REPO",
    "DATA_ROOT_DIR",
    "DATASET_NAME",
    "OPENVLA_PYTHON",
    "openvla_env",
]
missing_globals = [name for name in required_globals if name not in globals()]
assert not missing_globals, "Run Cell F first. Missing: " + ", ".join(missing_globals)

required_checkpoint_files = [
    "config.json",
    "dataset_statistics.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
]
missing_files = [name for name in required_checkpoint_files if not (L2_CHECKPOINT_DIR / name).exists()]
assert not missing_files, "The 20k merged checkpoint is incomplete. Missing: " + ", ".join(missing_files)
assert L2_EVALUATOR.exists(), f"Evaluator script is missing: {L2_EVALUATOR}"
assert TEST_EPISODE_INDICES, "Choose at least one held-out episode index."


L2_OUTPUT_DIR = (
    OLD_VERSIONS_RESULTS_DIR / "test_eval_visuals"
    / "third-person-20000-steps-v1"
    / datetime.now().strftime("%Y%m%d_%H%M%S")
)
L2_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

command = [
    str(OPENVLA_PYTHON),
    str(L2_EVALUATOR),
    "--checkpoint",
    str(L2_CHECKPOINT_DIR),
    "--data-root",
    str(DATA_ROOT_DIR),
    "--dataset-name",
    DATASET_NAME,
    "--openvla-repo",
    str(OPENVLA_REPO),
    "--output-dir",
    str(L2_OUTPUT_DIR),
    "--episode-indices",
    *[str(index) for index in TEST_EPISODE_INDICES],
    "--fps",
    str(TEST_VIDEO_FPS),
]
if MAX_STEPS_PER_EPISODE is not None:
    command.extend(["--max-steps", str(MAX_STEPS_PER_EPISODE)])

evaluation_env = openvla_env(
    {
        "TF_CPP_MIN_LOG_LEVEL": "3",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": "/tmp/openvla_l2_matplotlib",
    }
)

print("Held-out split: test")
print("Camera: third-person observation['image']")
print("Checkpoint:", L2_CHECKPOINT_DIR)
print("Output directory:", L2_OUTPUT_DIR)
print("Launching evaluator. The model is loaded only once for all selected episodes.\n")

# Stream progress as each group of predictions finishes.
process = subprocess.Popen(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env=evaluation_env,
)
assert process.stdout is not None
for line in process.stdout:
    print(line, end="")
return_code = process.wait()
if return_code != 0:
    raise RuntimeError(f"Held-out visual evaluation failed with exit code {return_code}.")


summary_path = L2_OUTPUT_DIR / "summary.json"
with summary_path.open("r", encoding="utf-8") as handle:
    summary = json.load(handle)

for episode in summary["episodes"]:
    print("\n" + "=" * 78)
    print(
        f"Held-out episode {episode['episode_index']:03d} | "
        f"{episode['steps']} steps | phase boundaries {episode['phase_boundaries']}"
    )
    print("Green = expert; red = 20k model.")
    display(NotebookImage(filename=episode["path_plot"]))
    display(NotebookImage(filename=episode["contact_sheet"]))
    if DISPLAY_VIDEO_INLINE:
        display(Video(episode["video"], embed=True, html_attributes="controls loop"))
    else:
        print("Video:", episode["video"])

print("\nSaved summary:", summary_path)
print(
    "Interpretation: this test reveals where predictions diverge while viewing expert states. "
    "Run Cell M afterward to test whether those errors compound in closed loop."
)
