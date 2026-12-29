#!/usr/bin/env python3
"""Replace the server tail of OpenVLA23_OFT.ipynb with the D3 OFT workflow."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import nbformat


NOTEBOOK = Path(__file__).resolve().parent / "OpenVLA23_OFT.ipynb"
BACKUP = NOTEBOOK.with_name(NOTEBOOK.name + ".pre_d3_oft_backup")


def cell_digest(cell) -> str:
    return hashlib.sha256(cell.source.encode("utf-8")).hexdigest()


def main() -> None:
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    if len(notebook.cells) < 19:
        raise RuntimeError("Expected the original notebook to contain at least 19 cells")
    preserved_digests = [cell_digest(cell) for cell in notebook.cells[1:19]]

    if not BACKUP.exists():
        shutil.copy2(NOTEBOOK, BACKUP)

    notebook.cells[0] = nbformat.v4.new_markdown_cell(
        """# OpenVLA-OFT D3: joint proprioception and continuous action chunks

This notebook preserves the existing Panda simulation and collection cells, then fine-tunes the official OpenVLA-OFT implementation on **D3**:

- 700 nominal + 100 boundary demonstrations; all recovery demonstrations are excluded.
- Input: fixed third-person image, language instruction, and `[q1, q2, q3, q4, q5, q6, q7, gripper_open_fraction]`.
- Output: an 8-step chunk of continuous 7D Cartesian actions.
- Objective: continuous L1 regression with parallel decoding, LoRA rank 32, and train-only q01/q99 normalization.

For OFT fine-tuning, start at the server section after Cell E. Use `TRAINING_MODE = "smoke"` first, then change it to `"full"`."""
    )

    md = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    tail = [
        md(
            """## Server: D3 OpenVLA-OFT fine-tuning

Run Cells F through K in order. Cell K defaults to three optimizer steps and does not save a checkpoint. After that succeeds, set `TRAINING_MODE = "full"` in Cell K."""
        ),
        code(
            """# Cell F: Paths and subprocess helpers for the dedicated OpenVLA-OFT workflow.
from pathlib import Path
import importlib.metadata as importlib_metadata
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

PROJECT_DIR = Path("/home/fariborz/projects/force-vla-colab")  # Adjust if this project moves.
OFT_REPO = Path("/home/fariborz/projects/openvla-oft")  # Official moojink/openvla-oft checkout.
OFT_PYTHON = Path("/home/fariborz/miniforge3/envs/openvla/bin/python")  # Python with RTX 5090 PyTorch.
if not OFT_PYTHON.exists():
    OFT_PYTHON = Path(sys.executable)
OFT_BIN_DIR = OFT_PYTHON.parent

D2_RAW_DIR = PROJECT_DIR / "loradata/panda_pickplace_rotation_recovery_v1_20260803_235336"
D3_RAW_DIR = PROJECT_DIR / "loradata/panda_pickplace_d3_nominal_boundary_v1"
D3_BUILDER_DIR = PROJECT_DIR / "rlds_dataset_builder/panda_pickplace_d3"
DATA_ROOT_DIR = PROJECT_DIR / "RLDS_TFDS"
DATASET_NAME = "panda_pickplace_d3"

PREPARE_D3_SCRIPT = PROJECT_DIR / "prepare_panda_d3.py"
OFT_SETUP_SCRIPT = PROJECT_DIR / "openvla_oft_d3_setup.py"
OFT_VERIFY_SCRIPT = PROJECT_DIR / "openvla_oft_d3_verify.py"
RUN_ROOT_DIR = PROJECT_DIR / "openvla_oft_d3_runs"
HF_CACHE_DIR = PROJECT_DIR / "hf_cache"

HF_TOKEN_IN_NOTEBOOK = ""  # Optional: use an environment variable instead when possible.
USE_WANDB_OFFLINE = False  # Set True to log locally without contacting wandb.ai.
RUN_OFT_TRAINING = True  # Set False to print/check configuration without launching training.

for path in (RUN_ROOT_DIR, HF_CACHE_DIR):
    path.mkdir(parents=True, exist_ok=True)

def oft_env(extra=None):
    env = os.environ.copy()
    env["HF_HOME"] = str(HF_CACHE_DIR)
    env["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    env.pop("TRANSFORMERS_CACHE", None)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"
    env["WANDB_MODE"] = "offline" if USE_WANDB_OFFLINE else "online"
    if HF_TOKEN_IN_NOTEBOOK.strip():
        env["HF_TOKEN"] = HF_TOKEN_IN_NOTEBOOK.strip()
        env["HUGGINGFACE_HUB_TOKEN"] = HF_TOKEN_IN_NOTEBOOK.strip()
    repo_path = str(OFT_REPO)
    old_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo_path + (os.pathsep + old_pythonpath if old_pythonpath else "")
    cuda_libs = sorted((OFT_PYTHON.parent.parent / "lib").glob("python*/site-packages/nvidia/cu13/lib"))
    if cuda_libs:
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = str(cuda_libs[0]) + (os.pathsep + old_ld if old_ld else "")
    if extra:
        env.update({str(key): str(value) for key, value in extra.items()})
    return env

def run(cmd, cwd=None, check=True, env=None):
    pretty = " ".join(shlex.quote(str(part)) for part in cmd)
    print("$", pretty)
    result = subprocess.run(
        [str(part) for part in cmd],
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(result.stdout)
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {pretty}")
    return result

print("Notebook Python:", sys.executable)
print("OFT Python:", OFT_PYTHON)
print("OFT repository:", OFT_REPO)
print("D3 raw directory:", D3_RAW_DIR)
print("D3 RLDS directory:", DATA_ROOT_DIR / DATASET_NAME / "1.0.0")
print("Run directory:", RUN_ROOT_DIR)"""
        ),
        code(
            """# Cell G: Create D3 as an exact filtered view of D2 and audit its mode counts.
# Adjustable only if the source/output dataset locations change.
for required in (PREPARE_D3_SCRIPT, D2_RAW_DIR / "manifest.jsonl"):
    assert required.exists(), f"Missing: {required}"

prepared = run(
    [
        OFT_PYTHON,
        PREPARE_D3_SCRIPT,
        "--source", D2_RAW_DIR,
        "--output", D3_RAW_DIR,
    ],
    env=oft_env({"CUDA_VISIBLE_DEVICES": ""}),
)
assert "PANDA_D3_RAW_READY" in prepared.stdout

rows = [json.loads(line) for line in (D3_RAW_DIR / "manifest.jsonl").read_text().splitlines()]
assert len(rows) == 800
assert sum(row["trajectory_mode"] == "nominal" for row in rows) == 700
assert sum(row["trajectory_mode"] == "boundary" for row in rows) == 100
assert not any("recovery" in row["trajectory_mode"] for row in rows)
D3_RAW_VERIFIED = True
print("D3 confirmed: 700 nominal + 100 boundary + 0 recovery episodes.")"""
        ),
        code(
            """# Cell H: Build the independent D3 RLDS dataset, or reuse its verified build.
REBUILD_D3_RLDS = False  # Set True only after intentionally changing the D3 builder or source selection.
D3_VERSION_DIR = DATA_ROOT_DIR / DATASET_NAME / "1.0.0"
builder_file = D3_BUILDER_DIR / "panda_pickplace_d3_dataset_builder.py"
assert globals().get("D3_RAW_VERIFIED", False), "Run Cell G first."
assert builder_file.is_file(), f"Missing builder: {builder_file}"

if REBUILD_D3_RLDS or not (D3_VERSION_DIR / "dataset_info.json").is_file():
    build_cmd = [
        OFT_PYTHON,
        "-m", "tensorflow_datasets.scripts.cli.main",
        "build",
        "--data_dir", DATA_ROOT_DIR,
    ]
    if REBUILD_D3_RLDS:
        build_cmd.append("--overwrite")
    run(
        build_cmd,
        cwd=D3_BUILDER_DIR,
        env=oft_env({"PANDA_D3_RAW_DIR": D3_RAW_DIR, "CUDA_VISIBLE_DEVICES": ""}),
    )
else:
    print("Reusing:", D3_VERSION_DIR)

split_probe = run(
    [
        OFT_PYTHON,
        "-c",
        (
            "import tensorflow_datasets as tfds; "
            f"b=tfds.builder('{DATASET_NAME}', data_dir=r'{DATA_ROOT_DIR}'); "
            "print(b.info.splits['train'].num_examples, b.info.splits['test'].num_examples)"
        ),
    ],
    env=oft_env({"CUDA_VISIBLE_DEVICES": ""}),
)
assert split_probe.stdout.strip().endswith("720 80")
D3_RLDS_VERIFIED = True
print("D3 RLDS confirmed: train=720, test=80.")"""
        ),
        code(
            """# Cell I: Clone and install the official OpenVLA-OFT code without replacing RTX 5090 PyTorch.
if not OFT_REPO.exists():
    run(["git", "clone", "https://github.com/moojink/openvla-oft.git", OFT_REPO])
else:
    print("Reusing existing OFT checkout; no reset/pull is performed:", OFT_REPO)

dependency_specs = [
    "accelerate>=0.25.0", "draccus==0.8.0", "einops", "huggingface_hub",
    "json-numpy", "jsonlines", "matplotlib", "peft==0.11.1", "protobuf<4",
    "rich", "sentencepiece==0.1.99", "timm==0.9.10", "tokenizers==0.19.1",
    "wandb", "tensorflow==2.15.0", "tensorflow_datasets==4.9.3",
    "tensorflow_graphics==2021.12.3", "diffusers==0.30.3", "imageio",
]
run([OFT_PYTHON, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", *dependency_specs])

# OFT requires this Transformers fork for bidirectional attention and parallel decoding.
transformers_probe = run(
    [
        OFT_PYTHON,
        "-c",
        (
            "from importlib.metadata import distribution; "
            "u=distribution('transformers').read_text('direct_url.json') or ''; "
            "print(u); raise SystemExit(0 if 'transformers-openvla-oft' in u else 2)"
        ),
    ],
    check=False,
    env=oft_env({"CUDA_VISIBLE_DEVICES": ""}),
)
if transformers_probe.returncode != 0:
    run([
        OFT_PYTHON, "-m", "pip", "install", "--force-reinstall", "--no-deps",
        "transformers @ git+https://github.com/moojink/transformers-openvla-oft.git",
    ])

run([OFT_PYTHON, "-m", "pip", "install", "--no-deps", "-e", OFT_REPO])
environment_probe = run(
    [
        OFT_PYTHON,
        "-c",
        (
            "import torch, transformers; "
            "from importlib.metadata import distribution; "
            "print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); "
            "print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); "
            "print('transformers', distribution('transformers').read_text('direct_url.json'))"
        ),
    ],
    env=oft_env(),
)
assert "transformers-openvla-oft" in environment_probe.stdout
assert "cuda True" in environment_probe.stdout
OFT_ENV_VERIFIED = True"""
        ),
        code(
            """# Cell J: Register D3, 8D joint proprioception, and Panda OFT constants.
assert globals().get("D3_RLDS_VERIFIED", False), "Run Cell H first."
assert globals().get("OFT_ENV_VERIFIED", False), "Run Cell I first."

registration = run(
    [OFT_PYTHON, OFT_SETUP_SCRIPT, "--repo", OFT_REPO],
    env=oft_env({"CUDA_VISIBLE_DEVICES": ""}),
)
assert "OPENVLA_OFT_D3_REGISTRATION_INSTALLED" in registration.stdout

constant_probe = run(
    [
        OFT_PYTHON,
        "-c",
        (
            "import sys; sys.argv.append('panda_d3'); "
            "from prismatic.vla.constants import ACTION_DIM, PROPRIO_DIM, NUM_ACTIONS_CHUNK; "
            "print(ACTION_DIM, PROPRIO_DIM, NUM_ACTIONS_CHUNK)"
        ),
    ],
    cwd=OFT_REPO,
    env=oft_env({"CUDA_VISIBLE_DEVICES": ""}),
)
assert constant_probe.stdout.strip().endswith("7 8 8")
OFT_D3_REGISTERED = True"""
        ),
        code(
            """# Cell K: Exercise real D3 statistics, proprio normalization, and OFT chunking before model loading.
assert globals().get("OFT_D3_REGISTERED", False), "Run Cell J first."
verification = run(
    [
        OFT_PYTHON,
        OFT_VERIFY_SCRIPT,
        "--repo", OFT_REPO,
        "--data-root", DATA_ROOT_DIR,
        "--dataset-name", DATASET_NAME,
    ],
    env=oft_env({"CUDA_VISIBLE_DEVICES": ""}),
)
assert "OPENVLA_OFT_D3_VERIFIED" in verification.stdout
OFT_D3_VERIFIED = True
print("Cell K passed: nonzero 8D proprio -> one proprio token; action chunks are 8 x 7.")"""
        ),
        md(
            """## OFT training smoke test and full run

The default below runs three optimizer steps with no checkpoint save or merge. A full run uses the same command and changes only the adjustable training values."""
        ),
        code(
            """# Cell L: Launch OpenVLA-OFT with continuous L1 chunks and joint proprioception.
TRAINING_MODE = "smoke"  # Change to "full" only after the three-step smoke test passes.
SMOKE_MAX_STEPS = 3  # Adjustable smoke-test optimizer steps.
FULL_MAX_STEPS = 50_000  # Adjustable full-run optimizer steps; evaluate saved checkpoints.

BATCH_SIZE = 1  # Keep at 1 for a 32 GB RTX 5090; raise only after measuring VRAM.
GRAD_ACCUMULATION_STEPS = 8  # Adjustable effective batch multiplier.
LORA_RANK = 32  # Official OFT LoRA rank.
LEARNING_RATE = 5e-4  # Official OFT starting learning rate.
IMAGE_AUG = True  # Recommended; inference must use the matching center crop.
SHUFFLE_BUFFER_SIZE = 1000  # Raise if host RAM permits.
FULL_SAVE_FREQ = 10_000  # Adjustable full-run checkpoint interval.
FULL_VAL_FREQ = 10_000  # Adjustable held-out test-split evaluation interval.
MERGE_LORA_DURING_FULL_TRAINING = True  # Requires roughly 30+ GB free disk for a merged 7B checkpoint.
MIN_FREE_DISK_GB_FOR_MERGE = 30  # Adjustable safety threshold.

assert globals().get("OFT_D3_VERIFIED", False), "Run Cells F-K before training."
assert TRAINING_MODE in {"smoke", "full"}

is_smoke = TRAINING_MODE == "smoke"
max_steps = SMOKE_MAX_STEPS if is_smoke else FULL_MAX_STEPS
save_freq = max_steps + 1000 if is_smoke else FULL_SAVE_FREQ
use_val_set = not is_smoke
merge_lora = False if is_smoke else MERGE_LORA_DURING_FULL_TRAINING
run_note = f"panda-d3-joint-proprio-oft-{'smoke' if is_smoke else 'full'}"

if merge_lora:
    free_gb = shutil.disk_usage(RUN_ROOT_DIR).free / 1024**3
    print("Free disk space:", round(free_gb, 1), "GB")
    assert free_gb >= MIN_FREE_DISK_GB_FOR_MERGE, (
        f"Free at least {MIN_FREE_DISK_GB_FOR_MERGE} GB before merged checkpoint saves; "
        "or set MERGE_LORA_DURING_FULL_TRAINING=False and merge later."
    )

torchrun = OFT_BIN_DIR / "torchrun"
torchrun = torchrun if torchrun.exists() else Path("torchrun")
cmd = [
    torchrun,
    "--standalone", "--nnodes", "1", "--nproc-per-node", "1",
    OFT_REPO / "vla-scripts/finetune.py",
    "--vla_path", "openvla/openvla-7b",
    "--data_root_dir", DATA_ROOT_DIR,
    "--dataset_name", DATASET_NAME,
    "--run_root_dir", RUN_ROOT_DIR,
    "--use_l1_regression", "True",
    "--use_diffusion", "False",
    "--use_film", "False",
    "--num_images_in_input", "1",
    "--use_proprio", "True",
    "--batch_size", str(BATCH_SIZE),
    "--grad_accumulation_steps", str(GRAD_ACCUMULATION_STEPS),
    "--lora_rank", str(LORA_RANK),
    "--learning_rate", str(LEARNING_RATE),
    "--image_aug", str(IMAGE_AUG),
    "--shuffle_buffer_size", str(SHUFFLE_BUFFER_SIZE),
    "--max_steps", str(max_steps),
    "--save_freq", str(save_freq),
    "--use_val_set", str(use_val_set),
    "--val_freq", str(FULL_VAL_FREQ),
    "--merge_lora_during_training", str(merge_lora),
    "--wandb_project", "openvla_oft_panda_d3",
    "--wandb_entity", "family-of-note-politecnico-di-milano",
    "--run_id_note", run_note,
]

print("Training mode:", TRAINING_MODE)
print("OFT input: third-person RGB + language + 8D joint/gripper proprio")
print("OFT output: 8 future actions x 7 continuous dimensions")
print("Effective batch size:", BATCH_SIZE * GRAD_ACCUMULATION_STEPS)
if is_smoke:
    print("Smoke mode: no checkpoint save and no LoRA merge.")

if not RUN_OFT_TRAINING:
    print("RUN_OFT_TRAINING=False; command is configured but was not launched.")
else:
    train_env = oft_env({"WANDB_MODE": "disabled" if is_smoke else os.environ.get("WANDB_MODE", "online")})
    start = time.time()
    training = run(cmd, cwd=OFT_REPO, env=train_env)
    print("Elapsed minutes:", round((time.time() - start) / 60, 2))
    assert training.returncode == 0
    OFT_TRAINING_FINISHED = True"""
        ),
        code(
            """# Cell M: Locate and validate the newest saved full OFT checkpoint.
# This cell reports no checkpoint after the default smoke run, which intentionally saves nothing.
checkpoint_candidates = sorted(
    [
        path
        for path in RUN_ROOT_DIR.glob("**/*")
        if path.is_dir()
        and (path / "dataset_statistics.json").is_file()
        and any(path.glob("action_head--*checkpoint.pt"))
        and any(path.glob("proprio_projector--*checkpoint.pt"))
    ],
    key=lambda path: path.stat().st_mtime,
)
if not checkpoint_candidates:
    print("No saved checkpoint yet. This is expected after TRAINING_MODE='smoke'.")
    LATEST_OFT_CHECKPOINT = None
else:
    LATEST_OFT_CHECKPOINT = checkpoint_candidates[-1]
    required_patterns = ["action_head--*checkpoint.pt", "proprio_projector--*checkpoint.pt"]
    for pattern in required_patterns:
        matches = list(LATEST_OFT_CHECKPOINT.glob(pattern))
        assert len(matches) == 1, (pattern, matches)
    stats = json.loads((LATEST_OFT_CHECKPOINT / "dataset_statistics.json").read_text())
    proprio_stats = stats[DATASET_NAME]["proprio"]
    assert len(proprio_stats["q01"]) == 8 and len(proprio_stats["q99"]) == 8
    print("Latest OFT checkpoint:", LATEST_OFT_CHECKPOINT)
    print("8D proprio statistics confirmed.")
    if not (LATEST_OFT_CHECKPOINT / "model.safetensors.index.json").exists():
        print("Checkpoint is unmerged; merge LoRA before using the standard OFT inference loader.")"""
        ),
        md(
            """## Optional held-out inference check

After a **merged full checkpoint** exists, the next cell loads one held-out D3 test observation, passes its eight measured proprio values, and requires an `8 x 7` continuous action chunk."""
        ),
        code(
            """# Cell N: Optional held-out OFT inference using image + language + measured 8D proprio.
RUN_HELDOUT_INFERENCE = False  # Set True only after Cell M finds a merged full checkpoint.

if not RUN_HELDOUT_INFERENCE:
    print("Held-out inference disabled.")
else:
    assert LATEST_OFT_CHECKPOINT is not None
    assert (LATEST_OFT_CHECKPOINT / "model.safetensors.index.json").is_file(), "A merged checkpoint is required."
    inference_code = '''
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import tensorflow_datasets as tfds

sys.argv.append("panda_d3")
sys.path.insert(0, {repo!r})
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, get_vla, get_vla_action
from prismatic.vla.constants import PROPRIO_DIM

checkpoint = {checkpoint!r}
dataset_name = {dataset_name!r}
builder = tfds.builder(dataset_name, data_dir={data_root!r})
episode = next(iter(builder.as_dataset(split="test", shuffle_files=False).take(1)))
step = next(iter(episode["steps"].take(1)))
state = np.concatenate([
    step["observation"]["joint_qpos"].numpy(),
    step["observation"]["gripper_open_fraction"].numpy(),
]).astype(np.float32)

cfg = SimpleNamespace(
    pretrained_checkpoint=checkpoint,
    use_l1_regression=True,
    use_diffusion=False,
    use_film=False,
    num_images_in_input=1,
    use_proprio=True,
    load_in_8bit=False,
    load_in_4bit=False,
    center_crop=True,
    lora_rank=32,
    unnorm_key=dataset_name,
    num_diffusion_steps_train=50,
    num_diffusion_steps_inference=50,
)
vla = get_vla(cfg)
processor = get_processor(cfg)
action_head = get_action_head(cfg, vla.llm_dim)
proprio_projector = get_proprio_projector(cfg, vla.llm_dim, PROPRIO_DIM)
observation = {{"full_image": step["observation"]["image"].numpy(), "state": state}}
instruction = step["language_instruction"].numpy().decode()
actions = np.asarray(get_vla_action(cfg, vla, processor, observation, instruction, action_head, proprio_projector))
assert actions.shape == (8, 7), actions.shape
assert np.all(np.isfinite(actions))
print("Held-out proprio:", state.tolist())
print("Predicted chunk shape:", actions.shape)
print("OPENVLA_OFT_D3_HELDOUT_INFERENCE_VERIFIED")
'''.format(
        repo=str(OFT_REPO),
        checkpoint=str(LATEST_OFT_CHECKPOINT),
        dataset_name=DATASET_NAME,
        data_root=str(DATA_ROOT_DIR),
    )
    inference = run([OFT_PYTHON, "-c", inference_code], cwd=OFT_REPO, env=oft_env())
    assert "OPENVLA_OFT_D3_HELDOUT_INFERENCE_VERIFIED" in inference.stdout"""
        ),
    ]

    notebook.cells = notebook.cells[:19] + tail
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)

    updated = nbformat.read(NOTEBOOK, as_version=4)
    if [cell_digest(cell) for cell in updated.cells[1:19]] != preserved_digests:
        raise AssertionError("An unrelated original cell changed")
    print("Updated:", NOTEBOOK)
    print("Backup:", BACKUP)
    print("Cells:", len(updated.cells))
    print("OPENVLA23_OFT_NOTEBOOK_UPDATED")


if __name__ == "__main__":
    main()
