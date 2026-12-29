"""Where everything in this project lives. Every notebook and script takes its folders from here.

If a folder moves, change it here and nowhere else. In a notebook or script:

    from paths import DATA_DIR, RESULTS_DIR
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"            # demos and datasets: loradata, RLDS_TFDS, T1, T1_duo, T2, T3
MODELS_DIR = PROJECT_DIR / "models"        # checkpoints, LoRA adapters, Hugging Face caches
RESULTS_DIR = PROJECT_DIR / "results"      # runs of OpenVLA36 and later, world_model_runs, logs
EXTERNAL_DIR = PROJECT_DIR / "external"    # other people's code: openvla, openvla-oft, fots, sparsh, mujoco_menagerie
HELPERS_DIR = PROJECT_DIR / "openvla_helpers"  # scripts the OpenVLA notebooks call
THESIS_DIR = PROJECT_DIR / "thesis"
ARCHIVE_DIR = PROJECT_DIR / "archive"

# Themes with their own notebooks; each keeps its outputs in its own results/ folder.
OLD_VERSIONS_DIR = PROJECT_DIR / "openvla_old_versions"  # OpenVLA03 - OpenVLA35
SLIP_CNN_DIR = PROJECT_DIR / "slip_cnn"
TACTILE_DIR = PROJECT_DIR / "tactile_sensor"
SIMULATION_DIR = PROJECT_DIR / "simulation_basics"
FINETUNING_DIR = PROJECT_DIR / "finetuning"

OLD_VERSIONS_RESULTS_DIR = OLD_VERSIONS_DIR / "results"
SLIP_CNN_RESULTS_DIR = SLIP_CNN_DIR / "results"
TACTILE_RESULTS_DIR = TACTILE_DIR / "results"
SIMULATION_RESULTS_DIR = SIMULATION_DIR / "results"
FINETUNING_RESULTS_DIR = FINETUNING_DIR / "results"
