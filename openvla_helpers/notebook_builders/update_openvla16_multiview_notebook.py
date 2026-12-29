#!/usr/bin/env python3
"""Apply the paired-view fine-tuning workflow to OpenVLA16_MultiView.ipynb."""

from __future__ import annotations

import json
import re
from pathlib import Path


NOTEBOOK = Path(__file__).with_name("OpenVLA16_MultiView.ipynb")


def lines(source: str) -> list[str]:
    return source.splitlines(keepends=True)


def set_cell(notebook: dict, index: int, source: str) -> None:
    cell = notebook["cells"][index]
    cell["source"] = lines(source)
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
        cell["outputs"] = []


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    # Cell F: use a separate adapter directory and expose the setup helpers.
    cell_f = "".join(notebook["cells"][20]["source"])
    old_adapter = (
        'ADAPTER_TMP_DIR = Path("/home/fariborz/projects/force-vla-colab/'
        'openvla_lora_adapter_tmp_third_person_v1")'
    )
    new_adapter = (
        'ADAPTER_TMP_DIR = Path("/home/fariborz/projects/force-vla-colab/'
        'openvla_lora_adapter_tmp_multiview_paired_v1")'
    )
    if old_adapter not in cell_f and new_adapter not in cell_f:
        raise RuntimeError("Could not locate Cell F adapter path")
    cell_f = cell_f.replace(old_adapter, new_adapter)
    helper_anchor = 'HF_CACHE_DIR = Path("/home/fariborz/projects/force-vla-colab/hf_cache")\n'
    helper_lines = '''HF_CACHE_DIR = Path("/home/fariborz/projects/force-vla-colab/hf_cache")
MULTIVIEW_SETUP_SCRIPT = Path("/home/fariborz/projects/force-vla-colab/openvla_multiview_setup.py")
MULTIVIEW_VERIFY_SCRIPT = Path("/home/fariborz/projects/force-vla-colab/openvla_multiview_verify.py")
'''
    if "MULTIVIEW_SETUP_SCRIPT" not in cell_f:
        if helper_anchor not in cell_f:
            raise RuntimeError("Could not locate Cell F HF cache path")
        cell_f = cell_f.replace(helper_anchor, helper_lines, 1)
    set_cell(notebook, 20, cell_f)

    set_cell(
        notebook,
        27,
        """# Cell I: Register paired third-person + wrist training with OpenVLA

This patches the local OpenVLA RLDS registration so each original timestep becomes two training samples in this exact order:

`third_person_t -> action_t`, then `wrist_t -> action_t`.

It also makes OpenVLA use the complete official `train` split and excludes the official `test` split from action-normalization statistics. The test and rollout cells still send only the third-person image to the trained model.
""",
    )

    set_cell(
        notebook,
        28,
        '''# Cell I: Install the paired-view registration into the local OpenVLA checkout.

for helper in [MULTIVIEW_SETUP_SCRIPT, MULTIVIEW_VERIFY_SCRIPT]:
    assert helper.is_file(), f"Missing multiview helper: {helper}"

run(
    [
        str(OPENVLA_PYTHON),
        str(MULTIVIEW_SETUP_SCRIPT),
        "--repo",
        str(OPENVLA_REPO),
    ],
    env=openvla_env({"CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3"}),
)

registration_probe = r"""
import inspect
import sys
sys.path.insert(0, "__REPO__")

from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
from prismatic.vla.datasets.rlds.oxe.mixtures import OXE_NAMED_MIXTURES
from prismatic.vla.datasets.rlds.oxe.transforms import OXE_STANDARDIZATION_TRANSFORMS

name = "__DATASET_NAME__"
config = OXE_DATASET_CONFIGS[name]
transform = OXE_STANDARDIZATION_TRANSFORMS[name]
source = inspect.getsource(transform)

assert config["image_obs_keys"]["primary"] == "image"
assert "tf.stack([third_person, wrist]" in source
assert "tf.repeat(action, repeats=2" in source
assert OXE_NAMED_MIXTURES[name] == [(name, 1.0)]

print("Config:", config)
print("Mixture:", OXE_NAMED_MIXTURES[name])
print("CONFIRMED: paired third-person/wrist transform is registered.")
"""
registration_probe = registration_probe.replace("__REPO__", str(OPENVLA_REPO))
registration_probe = registration_probe.replace("__DATASET_NAME__", DATASET_NAME)

run(
    [str(OPENVLA_PYTHON), "-c", registration_probe],
    env=openvla_env({"CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3"}),
)
''',
    )

    set_cell(
        notebook,
        29,
        '''# Cell J: Prove paired-view/action alignment before training.
# This checks the real TFDS data in OPENVLA_PYTHON, without loading the 7B model.

verification = run(
    [
        str(OPENVLA_PYTHON),
        str(MULTIVIEW_VERIFY_SCRIPT),
        "--repo",
        str(OPENVLA_REPO),
        "--data-root",
        str(DATA_ROOT_DIR),
        "--dataset-name",
        DATASET_NAME,
    ],
    env=openvla_env({"CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3"}),
)

assert "MULTIVIEW_PAIRING_VERIFIED" in verification.stdout
DATASET_VERIFICATION_OK = True
print("Cell J passed. Cell K can now run a smoke or full fine-tune.")
''',
    )

    set_cell(
        notebook,
        30,
        """# Cell K: Launch paired-view OpenVLA LoRA fine-tuning

Use `TRAINING_MODE = "smoke"` for a few optimizer steps with no checkpoint merge. Use `"full"` for the recommended 30,000-step run. Full mode checks free disk space before starting because one merged OpenVLA checkpoint is approximately 15 GB.
""",
    )

    set_cell(
        notebook,
        31,
        '''# Cell K: Train on both camera views; inference remains third-person only.

TRAINING_MODE = "full"  # "smoke" or "full"
SMOKE_MAX_STEPS = 3
FULL_MAX_STEPS = 30_000

BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
LORA_RANK = 16
LEARNING_RATE = 5e-4
USE_QUANTIZATION = False
IMAGE_AUG = False
SHUFFLE_BUFFER_SIZE = 1000
MIN_FREE_DISK_GB_FOR_MERGED_CHECKPOINT = 25

assert globals().get("DATASET_VERIFICATION_OK", False), "Run Cells I and J successfully before Cell K."
assert TRAINING_MODE in {"smoke", "full"}

if not RUN_LORA_TRAINING:
    print("RUN_LORA_TRAINING is False. Set it to True in Cell F, then rerun Cell K.")
else:
    is_smoke = TRAINING_MODE == "smoke"
    max_steps = SMOKE_MAX_STEPS if is_smoke else FULL_MAX_STEPS
    save_steps = max_steps + 1000 if is_smoke else max_steps
    run_note = (
        f"multiview-paired-smoke-{max_steps}-no-checkpoint"
        if is_smoke
        else f"multiview-paired-{max_steps}-steps-v1"
    )

    if is_smoke:
        selected_run_root = Path("/home/fariborz/projects/force-vla-colab/openvla_multiview_smoke_runs")
        selected_adapter_root = Path("/home/fariborz/projects/force-vla-colab/openvla_multiview_smoke_adapters")
    else:
        selected_run_root = RUN_ROOT_DIR
        selected_adapter_root = ADAPTER_TMP_DIR
        free_gb = shutil.disk_usage(RUN_ROOT_DIR).free / (1024 ** 3)
        print("Free disk space:", round(free_gb, 1), "GB")
        assert free_gb >= MIN_FREE_DISK_GB_FOR_MERGED_CHECKPOINT, (
            f"Only {free_gb:.1f} GB is free. Free at least "
            f"{MIN_FREE_DISK_GB_FOR_MERGED_CHECKPOINT} GB before full training so the final merged model can be saved."
        )

    selected_run_root.mkdir(parents=True, exist_ok=True)
    selected_adapter_root.mkdir(parents=True, exist_ok=True)

    env_overrides = {"TF_CPP_MIN_LOG_LEVEL": "3"}
    if is_smoke:
        env_overrides["WANDB_MODE"] = "disabled"
    env = openvla_env(env_overrides)

    torchrun = OPENVLA_BIN_DIR / "torchrun"
    torchrun_cmd = str(torchrun) if torchrun.exists() else "torchrun"
    cmd = [
        torchrun_cmd,
        "--standalone",
        "--nnodes", "1",
        "--nproc-per-node", "1",
        str(OPENVLA_REPO / "vla-scripts/finetune.py"),
        "--vla_path", "openvla/openvla-7b",
        "--data_root_dir", str(DATA_ROOT_DIR),
        "--dataset_name", DATASET_NAME,
        "--run_root_dir", str(selected_run_root),
        "--adapter_tmp_dir", str(selected_adapter_root),
        "--lora_rank", str(LORA_RANK),
        "--batch_size", str(BATCH_SIZE),
        "--grad_accumulation_steps", str(GRAD_ACCUM_STEPS),
        "--learning_rate", str(LEARNING_RATE),
        "--image_aug", str(IMAGE_AUG),
        "--shuffle_buffer_size", str(SHUFFLE_BUFFER_SIZE),
        "--save_steps", str(save_steps),
        "--max_steps", str(max_steps),
        "--use_quantization", str(USE_QUANTIZATION),
        "--wandb_project", "openvla_panda_pickplace_sim",
        "--wandb_entity", "family-of-note-politecnico-di-milano",
        "--run_id_note", run_note,
    ]

    print("Training mode:", TRAINING_MODE)
    print("Paired training transitions: 46,440 (23,220 third-person + 23,220 wrist)")
    print("Effective batch size:", BATCH_SIZE * GRAD_ACCUM_STEPS)
    print("Optimizer steps:", max_steps)
    print("Run note:", run_note)
    if is_smoke:
        print("Smoke mode intentionally does not save or merge a checkpoint.")

    start = time.time()
    result = subprocess.run(cmd, cwd=str(OPENVLA_REPO), env=env, text=True)
    print("Training command exit code:", result.returncode)
    print("Elapsed minutes:", round((time.time() - start) / 60, 2))
    if result.returncode != 0:
        raise RuntimeError("Paired-view LoRA training failed. Check the output above.")
''',
    )

    set_cell(
        notebook,
        33,
        '''from datetime import datetime

MULTIVIEW_RUN_TAG_PREFIX = "multiview-paired-"
required_files = [
    "config.json",
    "dataset_statistics.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
]

candidates = [
    path
    for path in RUN_ROOT_DIR.iterdir()
    if path.is_dir()
    and MULTIVIEW_RUN_TAG_PREFIX in path.name
    and "smoke" not in path.name
    and all((path / name).exists() for name in required_files)
]
assert candidates, (
    "No complete paired-view checkpoint was found. Run Cell K in full mode after "
    "freeing enough disk space for the merged model."
)

MULTIVIEW_CHECKPOINT_DIR = max(candidates, key=lambda path: path.stat().st_mtime)
print("Paired-view checkpoint:")
print(MULTIVIEW_CHECKPOINT_DIR)
print("Modified:", datetime.fromtimestamp(MULTIVIEW_CHECKPOINT_DIR.stat().st_mtime))
''',
    )

    cell_l = "".join(notebook["cells"][34]["source"])
    cell_l = cell_l.replace(
        "# For now it's just testing on the wrist view camera.",
        "# Deployment check: use only the held-out third-person image.",
    )
    old_selection = '''run_dirs = [p for p in RUN_ROOT_DIR.iterdir() if p.is_dir()]
assert run_dirs, f"No run directories found in {RUN_ROOT_DIR}. Did Cell K save a checkpoint?"
latest_run = max(run_dirs, key=lambda p: p.stat().st_mtime)
print("Latest run:", latest_run)
'''
    new_selection = '''assert "MULTIVIEW_CHECKPOINT_DIR" in globals(), "Run the checkpoint-identification cell above first."
latest_run = Path(MULTIVIEW_CHECKPOINT_DIR)
print("Paired-view model, third-person evaluation:", latest_run)
'''
    if old_selection not in cell_l:
        raise RuntimeError("Could not locate Cell L checkpoint selection")
    cell_l = cell_l.replace(old_selection, new_selection, 1)
    cell_l = cell_l.replace('preview_path = sample_dir / "eval_wrist.jpg"', 'preview_path = sample_dir / "eval_third_person.jpg"')
    cell_l = cell_l.replace('step0["observation"]["wrist_image"]', 'step0["observation"]["image"]')
    set_cell(notebook, 34, cell_l)

    set_cell(
        notebook,
        36,
        '''# Confirm that training duplicates each timestep across both camera views.
import inspect
import sys

sys.path.insert(0, str(OPENVLA_REPO))
from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
from prismatic.vla.datasets.rlds.oxe.transforms import OXE_STANDARDIZATION_TRANSFORMS

config = OXE_DATASET_CONFIGS[DATASET_NAME]
transform_source = inspect.getsource(OXE_STANDARDIZATION_TRANSFORMS[DATASET_NAME])

print("Primary stream after standardization:", config["image_obs_keys"]["primary"])
print("Uses third-person source:", 'trajectory["observation"]["image"]' in transform_source)
print("Uses wrist source:", 'trajectory["observation"]["wrist_image"]' in transform_source)
print("Repeats each action twice:", "tf.repeat(action, repeats=2" in transform_source)
print("Evaluation camera remains third-person in Cells L, L2, and M.")
''',
    )

    cell_l2 = "".join(notebook["cells"][39]["source"])
    cell_l2 = cell_l2.replace(
        "# Cell L2: Visually inspect the 20,000-step model on held-out test episodes.",
        "# Cell L2: Visually inspect the paired-view model using held-out third-person images only.",
    )
    checkpoint_pattern = re.compile(
        r'# Explicitly select the complete merged 20,000-step third-person checkpoint\.\n'
        r'L2_CHECKPOINT_DIR = Path\(\n.*?\n\)\n',
        re.DOTALL,
    )
    replacement = '''# Evaluate the paired-view checkpoint with third-person observations only.
assert "MULTIVIEW_CHECKPOINT_DIR" in globals(), "Run the checkpoint-identification cell first."
L2_CHECKPOINT_DIR = Path(MULTIVIEW_CHECKPOINT_DIR)
'''
    if not checkpoint_pattern.search(cell_l2):
        raise RuntimeError("Could not locate Cell L2 checkpoint block")
    cell_l2 = checkpoint_pattern.sub(replacement, cell_l2, count=1)
    cell_l2 = cell_l2.replace('/ "third-person-20000-steps-v1"', '/ "multiview-paired-third-person-eval"')
    cell_l2 = cell_l2.replace("Green = expert; red = 20k model.", "Green = expert; red = paired-view model.")
    set_cell(notebook, 39, cell_l2)

    cell_m = "".join(notebook["cells"][42]["source"])
    cell_m = cell_m.replace(
        '    "RUN_ROOT_DIR", "OPENVLA_REPO", "OPENVLA_PYTHON", "DATASET_NAME", "openvla_env",',
        '    "RUN_ROOT_DIR", "OPENVLA_REPO", "OPENVLA_PYTHON", "DATASET_NAME", "openvla_env", "MULTIVIEW_CHECKPOINT_DIR",',
    )
    checkpoint_pattern = re.compile(
        r'checkpoint_dir = Path\(\n'
        r'    "/home/fariborz/projects/force-vla-colab/openvla_lora_runs/"\n'
        r'    "openvla-7b\+panda_pickplace_sim.*?"\n'
        r'\)\n\n'
        r'assert "third-person-20000-steps-v1" in checkpoint_dir\.name, \(\n'
        r'    "The selected checkpoint does not look like the 20000-step third-person run\."\n'
        r'\)\n',
        re.DOTALL,
    )
    replacement = '''checkpoint_dir = Path(MULTIVIEW_CHECKPOINT_DIR)
assert "multiview-paired-" in checkpoint_dir.name, (
    "The selected checkpoint is not a paired-view fine-tuned run."
)
'''
    if not checkpoint_pattern.search(cell_m):
        raise RuntimeError("Could not locate Cell M checkpoint block")
    cell_m = checkpoint_pattern.sub(replacement, cell_m, count=1)
    cell_m = cell_m.replace("Explicitly using third-person checkpoint:", "Using paired-view checkpoint with third-person rollout input:")
    set_cell(notebook, 42, cell_m)

    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {NOTEBOOK}")


if __name__ == "__main__":
    main()
