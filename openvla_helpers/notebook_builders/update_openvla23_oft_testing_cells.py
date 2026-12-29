#!/usr/bin/env python3
"""Append the OFT-adapted Version 22 testing section to OpenVLA23_OFT.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "OpenVLA23_OFT.ipynb"
REFERENCE = ROOT / "OpenVLA22_SingleView_CL.ipynb"
MARKER = "# Testing the fine-tuned model"


def replace_once(source: str, old: str, new: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected one occurrence, found {count}: {old[:80]!r}")
    return source.replace(old, new, 1)


def replace_between(source: str, start: str, end: str, replacement: str) -> str:
    start_index = source.index(start)
    end_index = source.index(end, start_index)
    return source[:start_index] + replacement + source[end_index + len(end) :]


def adapt_rollout(source: str) -> str:
    source = replace_once(
        source,
        "# Cell M: Closed-loop MuJoCo rollout with latest fine-tuned OpenVLA checkpoint.\n"
        "# Uses only the live third-person image + prompt.\n"
        "# It does not read TFDS actions or expert waypoint actions.",
        "# Cell P: Out-of-distribution closed-loop MuJoCo rollout with OpenVLA-OFT.\n"
        "# Every policy query uses live third-person RGB, language, and measured 8D proprio.\n"
        "# The full 8 x 7 action chunk is executed open-loop; no TFDS/expert actions are read.",
    )
    source = source.replace("OPENVLA_REPO", "OFT_REPO")
    source = source.replace("OPENVLA_PYTHON", "OFT_PYTHON")
    source = source.replace("openvla_env", "oft_env")
    source = source.replace("SINGLE_VIEW_CHECKPOINT_DIR", "LATEST_OFT_CHECKPOINT")

    source = replace_once(
        source,
        "N_ROLLOUTS = 1\n"
        "MAX_POLICY_QUERIES = 150\n"
        "CONTROL_HORIZON_S = 0.1\n"
        "VIDEO_FPS = round(1.0 / CONTROL_HORIZON_S)\n"
        "ROLLOUT_SEED = 7\n\n"
        "RANDOMIZATION_TOL_M = 0.010  # 10 mm cube XY jitter and 10 mm robot EE jitter\n"
        "WRIST_IMAGE_SIZE = 256",
        "N_ROLLOUTS = 1\n"
        "MAX_EXECUTED_ACTIONS = 150  # 15 simulated seconds at the D3 10 Hz control rate.\n"
        "ACTIONS_PER_CHUNK = 8  # Execute the complete OFT chunk before the next observation.\n"
        "CONTROL_HORIZON_S = 0.1\n"
        "VIDEO_FPS = round(1.0 / CONTROL_HORIZON_S)\n"
        "ROLLOUT_SEED = 7\n"
        "DISPLAY_ROLLOUT_VIDEOS = True\n\n"
        "# D3 trained on cube x=[0.47, 0.53], y=[-0.04, 0.04]. These starts are outside it.\n"
        "OOD_CUBE_STARTS = np.array([\n"
        "    [0.455, -0.060, 0.085],\n"
        "    [0.545, 0.060, 0.085],\n"
        "    [0.455, 0.060, 0.085],\n"
        "    [0.545, -0.060, 0.085],\n"
        "], dtype=np.float64)\n"
        "OOD_EE_JITTER_M = 0.035\n"
        "WRIST_IMAGE_SIZE = 256",
    )

    source = replace_once(
        source,
        "checkpoint_dir = Path(LATEST_OFT_CHECKPOINT)\n\n"
        "assert \"rotation-recovery-single-view-\" in checkpoint_dir.name\n"
        "assert \"smoke\" not in checkpoint_dir.name\n\n"
        "print(\"Using single-view checkpoint with third-person rollout input:\")\n"
        "print(checkpoint_dir)",
        "assert LATEST_OFT_CHECKPOINT is not None, \"Run Cell M first.\"\n"
        "checkpoint_dir = Path(LATEST_OFT_CHECKPOINT)\n"
        "required_checkpoint_files = [\n"
        "    \"config.json\", \"dataset_statistics.json\", \"model.safetensors.index.json\",\n"
        "    \"preprocessor_config.json\", \"tokenizer_config.json\",\n"
        "]\n"
        "missing_checkpoint_files = [\n"
        "    name for name in required_checkpoint_files if not (checkpoint_dir / name).is_file()\n"
        "]\n"
        "assert not missing_checkpoint_files, \"Incomplete merged checkpoint: \" + \", \".join(missing_checkpoint_files)\n"
        "assert any(checkpoint_dir.glob(\"action_head--*checkpoint.pt\"))\n"
        "assert any(checkpoint_dir.glob(\"proprio_projector--*checkpoint.pt\"))\n"
        "assert 1 <= ACTIONS_PER_CHUNK <= 8\n\n"
        "print(\"Using merged OpenVLA-OFT checkpoint:\")\n"
        "print(checkpoint_dir)\n"
        "print(\"Policy input: third-person RGB + language + live 8D proprio\")\n"
        "print(f\"Chunk execution: {ACTIONS_PER_CHUNK}/8 actions per policy query\")",
    )
    source = source.replace(
        "openvla_closed_loop_third_person_", "openvla_oft_ood_closed_loop_"
    )
    source = source.replace(
        "Run the MuJoCo setup/helper cells and Cell F first. Missing: ",
        "Run Cells 2, 3, 4, A, B, C, F, M, and the LoRA merge cell first. Missing: ",
    )

    worker_code = '''worker_code = f"""
import json, sys, time
from pathlib import Path
from types import SimpleNamespace

sys.argv.append("panda_d3")
sys.path.insert(0, {json.dumps(str(OFT_REPO))})

import numpy as np
import torch
from PIL import Image
from experiments.robot.openvla_utils import (
    get_action_head,
    get_processor,
    get_proprio_projector,
    get_vla,
    get_vla_action,
)
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM

checkpoint_dir = Path({json.dumps(str(checkpoint_dir))})
dataset_name = {json.dumps(DATASET_NAME)}
assert (NUM_ACTIONS_CHUNK, ACTION_DIM, PROPRIO_DIM) == (8, 7, 8)
assert torch.cuda.is_available(), "CUDA is required for OpenVLA-OFT rollout inference."

cfg = SimpleNamespace(
    pretrained_checkpoint=str(checkpoint_dir),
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

print("OPENVLA_OFT_WORKER_LOADING", str(checkpoint_dir), flush=True)
vla = get_vla(cfg)
processor = get_processor(cfg)
action_head = get_action_head(cfg, vla.llm_dim)
proprio_projector = get_proprio_projector(cfg, vla.llm_dim, PROPRIO_DIM)
print("OPENVLA_OFT_WORKER_READY", flush=True)

for line in sys.stdin:
    try:
        req = json.loads(line)
        image = np.asarray(Image.open(req["image_path"]).convert("RGB"))
        proprio = np.asarray(req["proprio"], dtype=np.float32).reshape(-1)
        if proprio.shape != (PROPRIO_DIM,) or not np.all(np.isfinite(proprio)):
            raise ValueError(f"Invalid proprio: {{proprio}}")
        observation = {{"full_image": image, "state": proprio.copy()}}
        start = time.perf_counter()
        actions = np.asarray(
            get_vla_action(
                cfg,
                vla,
                processor,
                observation,
                req["task"],
                action_head,
                proprio_projector,
            ),
            dtype=np.float32,
        )
        if actions.shape != (NUM_ACTIONS_CHUNK, ACTION_DIM):
            raise ValueError(f"Expected 8x7 action chunk, got {{actions.shape}}")
        if not np.all(np.isfinite(actions)):
            raise ValueError("OFT action chunk contains NaN or infinity")
        print("OPENVLA_OFT_WORKER_RESULT " + json.dumps({{
            "id": req.get("id"),
            "actions": actions.tolist(),
            "inference_s": time.perf_counter() - start,
        }}), flush=True)
    except Exception as exc:
        print("OPENVLA_OFT_WORKER_ERROR " + json.dumps({{"error": repr(exc)}}), flush=True)
"""'''
    source = replace_between(
        source,
        'worker_code = f"""',
        '"""\n\ndef start_worker():',
        worker_code + "\n\ndef start_worker():",
    )
    source = source.replace(
        'if line.startswith("OPENVLA_WORKER_READY"):',
        'if line.startswith("OPENVLA_OFT_WORKER_READY"):',
    )

    predict_function = '''def predict_action_chunk(proc, image_path, proprio, request_id):
    proprio = np.asarray(proprio, dtype=np.float32).reshape(-1)
    assert proprio.shape == (8,) and np.all(np.isfinite(proprio))
    proc.stdin.write(json.dumps({
        "id": int(request_id),
        "image_path": str(image_path),
        "task": TASK_PROMPT,
        "proprio": proprio.tolist(),
    }) + "\\n")
    proc.stdin.flush()

    tail = []
    start = time.time()
    while time.time() - start < 600:
        ready, _, _ = select.select([proc.stdout], [], [], 0.5)
        if ready:
            line = proc.stdout.readline()
            if not line:
                continue
            tail.append(line.rstrip())
            if line.startswith("OPENVLA_OFT_WORKER_RESULT "):
                payload = json.loads(line.split(" ", 1)[1])
                actions = np.asarray(payload["actions"], dtype=np.float32)
                assert actions.shape == (8, 7), actions.shape
                assert np.all(np.isfinite(actions))
                return actions, payload
            if line.startswith("OPENVLA_OFT_WORKER_ERROR "):
                raise RuntimeError(line)
        if proc.poll() is not None:
            raise RuntimeError("OpenVLA-OFT worker exited during prediction:\\n" + "\\n".join(tail[-40:]))
    raise TimeoutError("Timed out waiting for OpenVLA-OFT action chunk.")

def render_rgb'''
    source = replace_between(
        source,
        "def predict_action(proc, image_path, request_id):",
        "def render_rgb",
        predict_function,
    )

    randomize_and_proprio = '''def randomize_start(rng, rollout_idx):
    cube_pos = OOD_CUBE_STARTS[rollout_idx % len(OOD_CUBE_STARTS)].copy()
    assert cube_pos[0] < 0.47 or cube_pos[0] > 0.53
    assert cube_pos[1] < -0.04 or cube_pos[1] > 0.04

    reset_task_state_randomized(cube_pos=cube_pos, robot_joint_noise=None, settle_steps=60)
    nominal_ee = get_ee_pose()["position"].copy()
    direction = rng.normal(size=3)
    direction /= max(np.linalg.norm(direction), 1e-12)
    ee_delta = direction * OOD_EE_JITTER_M
    ee_target = np.clip(nominal_ee + ee_delta, WORKSPACE_LOW, WORKSPACE_HIGH)

    qpos_target = solve_hand_position_ik(ee_target, seed_qpos=current_arm_qpos_dict())
    set_arm_qpos(qpos_target)
    set_gripper_opening(0.04)
    for _ in range(60):
        set_arm_position_targets(qpos_target)
        set_gripper_opening(0.04)
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    return {
        "cube_start": cube_pos.tolist(),
        "robot_ee_start_delta_m": (get_ee_pose()["position"] - nominal_ee).tolist(),
        "outside_d3_cube_xy_envelope": True,
    }

def current_oft_proprio():
    joint_qpos = np.asarray(data.qpos[ARM_QPOS_ADR], dtype=np.float32)
    gripper_fraction = np.float32(np.clip(current_finger_opening_m() / 0.04, 0.0, 1.0))
    proprio = np.concatenate([joint_qpos, [gripper_fraction]]).astype(np.float32)
    assert proprio.shape == (8,) and np.all(np.isfinite(proprio))
    return proprio

def adapt_openvla_action'''
    source = replace_between(
        source,
        "def randomize_start(rng):",
        "def adapt_openvla_action",
        randomize_and_proprio,
    )

    rollout_loop = '''        try:
            executed_action_count = 0
            query_idx = 0
            policy_queries = []
            while executed_action_count < MAX_EXECUTED_ACTIONS:
                policy_rgb = render_rgb(policy_renderer, policy_camera)
                image_path = rollout_dir / f"query_{query_idx:03d}_third_person.png"
                Image.fromarray(policy_rgb).save(image_path)

                query_proprio = current_oft_proprio()
                action_chunk, pred_info = predict_action_chunk(
                    worker,
                    image_path,
                    query_proprio,
                    request_id=query_idx,
                )
                steps_this_query = min(
                    ACTIONS_PER_CHUNK,
                    len(action_chunk),
                    MAX_EXECUTED_ACTIONS - executed_action_count,
                )
                query_record = {
                    "query": int(query_idx),
                    "image": str(image_path),
                    "proprio_input": query_proprio.tolist(),
                    "predicted_action_chunk": action_chunk.tolist(),
                    "executed_chunk_actions": int(steps_this_query),
                    "inference_s": float(pred_info["inference_s"]),
                }

                for chunk_step in range(steps_this_query):
                    measured_proprio_before = current_oft_proprio()
                    (
                        raw,
                        clipped,
                        qpos_target,
                        ee_target,
                        ee_target_quat,
                        gripper_opening,
                        ik_info,
                    ) = adapt_openvla_action(action_chunk[chunk_step])
                    gripper_before_m = current_finger_opening_m()
                    controller_info = step_controller(
                        qpos_target,
                        ee_target,
                        ee_target_quat,
                        gripper_opening,
                        qpos_frames,
                    )
                    gripper_after_m = current_finger_opening_m()
                    finger_qpos_after_m = np.asarray(
                        data.qpos[FINGER_QPOS_ADR], dtype=np.float64
                    ).copy()
                    measured_proprio_after = current_oft_proprio()

                    ee_pose_after = get_ee_pose()
                    ee_pos = ee_pose_after["position"].copy()
                    orientation_error_deg = float(np.rad2deg(np.linalg.norm(
                        quat_error_world(ee_target_quat, ee_pose_after["quat_wxyz"])
                    )))
                    cube_pos = get_cube_pose()["position"].copy()
                    rec = {
                        "action_step": int(executed_action_count),
                        "query": int(query_idx),
                        "chunk_step": int(chunk_step),
                        "image": str(image_path),
                        "camera_view": POLICY_CAMERA_VIEW,
                        "source": "fine_tuned_openvla_oft_action_chunk",
                        "query_proprio_input": query_proprio.tolist(),
                        "measured_proprio_before_action": measured_proprio_before.tolist(),
                        "measured_proprio_after_action": measured_proprio_after.tolist(),
                        "raw_openvla_action": raw.tolist(),
                        "clipped_controller_action": clipped.tolist(),
                        "ee_target": ee_target.tolist(),
                        "ee_target_quat_wxyz": ee_target_quat.tolist(),
                        "ee_after": ee_pos.tolist(),
                        "ee_after_quat_wxyz": ee_pose_after["quat_wxyz"].tolist(),
                        "rotation_command_deg": np.rad2deg(clipped[3:6]).tolist(),
                        "orientation_tracking_error_deg": orientation_error_deg,
                        "pose_ik": ik_info,
                        "cartesian_controller": controller_info,
                        "cube_after_eval_only": cube_pos.tolist(),
                        "gripper_opening_m": float(gripper_opening),
                        "gripper_target_open_fraction": float(clipped[6]),
                        "gripper_target_per_finger_m": float(gripper_opening),
                        "gripper_before_per_finger_m": float(gripper_before_m),
                        "gripper_after_per_finger_m": float(gripper_after_m),
                        "gripper_after_total_width_m": float(2.0 * gripper_after_m),
                        "finger_qpos_after_m": finger_qpos_after_m.tolist(),
                    }
                    records.append(rec)
                    print(
                        f"[rollout {rollout_idx} q{query_idx:02d} h{chunk_step}] "
                        f"step={executed_action_count:03d} "
                        f"raw={np.round(raw, 4).tolist()} clipped={np.round(clipped, 4).tolist()} "
                        f"proprio_gripper={query_proprio[-1]:.3f} "
                        f"position_error_mm={controller_info['endpoint_position_error_m'] * 1000.0:.3f} "
                        f"orientation_error_deg={orientation_error_deg:.3f} "
                        f"ee={np.round(ee_pos, 3).tolist()} cube={np.round(cube_pos, 3).tolist()}"
                    )
                    executed_action_count += 1

                policy_queries.append(query_record)
                query_idx += 1
        finally:
            policy_renderer.close()'''
    source = replace_between(
        source,
        "        try:\n            for query_idx in range(MAX_POLICY_QUERIES):",
        "        finally:\n            policy_renderer.close()",
        rollout_loop,
    )
    source = replace_once(
        source,
        "        start_info = randomize_start(rng)",
        "        start_info = randomize_start(rng, rollout_idx)",
    )

    source = replace_once(
        source,
        '"closed_loop_note": "No TFDS/expert actions are used. OpenVLA 7D actions are executed by an ideal 500 Hz Cartesian feedback controller with arm-state projection; cube contacts and gripper dynamics remain simulated.",',
        '"closed_loop_note": "No TFDS/expert actions are used. OpenVLA-OFT receives live 8D proprio and predicts 8x7 chunks; each selected chunk action is executed by an ideal 500 Hz Cartesian feedback controller with arm-state projection while cube contacts and gripper dynamics remain simulated.",\n'
        '            "action_chunk_length": 8,\n'
        '            "actions_executed_per_query": int(ACTIONS_PER_CHUNK),\n'
        '            "max_executed_actions": int(MAX_EXECUTED_ACTIONS),\n'
        '            "proprio_convention": "[q1, q2, q3, q4, q5, q6, q7, measured_gripper_open_fraction]",',
    )
    source = replace_once(
        source,
        '            "records": records,',
        '            "policy_queries": policy_queries,\n            "records": records,',
    )
    source = replace_once(
        source,
        "        display(Video(str(world_video), embed=False, width=640))\n"
        "        display(Video(str(wrist_video), embed=False, width=320))\n"
        "        display(Video(str(grasp_front_video), embed=False, width=480))\n"
        "        display(Video(str(grasp_corner_video), embed=False, width=480))",
        "        if DISPLAY_ROLLOUT_VIDEOS:\n"
        "            display(Video(str(world_video), embed=False, width=640))\n"
        "            display(Video(str(wrist_video), embed=False, width=320))\n"
        "            display(Video(str(grasp_front_video), embed=False, width=480))\n"
        "            display(Video(str(grasp_corner_video), embed=False, width=480))",
    )
    source = replace_once(
        source,
        "        worker.terminate()",
        "        worker.terminate()\n"
        "        try:\n"
        "            worker.wait(timeout=30)\n"
        "        except subprocess.TimeoutExpired:\n"
            "            worker.kill()\n"
            "            worker.wait(timeout=30)",
    )
    source = source.replace(
        '"max_rotation_per_query_deg"', '"max_rotation_per_action_deg"'
    )
    return source


def adapt_diagnostics(source: str) -> str:
    source = source.replace(
        "# Cell M2: Closed-loop OpenVLA/controller/robot diagnostics.",
        "# Cell P2: OpenVLA-OFT chunk/controller/robot/proprio diagnostics.",
    )
    source = source.replace("OpenVLA requested", "OpenVLA-OFT requested")
    source = source.replace("OpenVLA request", "OpenVLA-OFT action")
    source = source.replace("OpenVLA delta", "OpenVLA-OFT delta")
    source = source.replace("OpenVLA gripper output", "OpenVLA-OFT gripper output")
    source = source.replace("Policy query (", "Executed action step (")
    source = source.replace(" / query", " / executed action")
    source = source.replace(
        "opposite-sign queries", "opposite-sign action steps"
    )
    source = source.replace("Run Cell M0 first", "Run Cell P0 first")
    source = source.replace(
        "Before query q is the measured pose after query q-1.",
        "Before action step s is the measured pose after action step s-1.",
    )
    source = source.replace(
        "Before query q is the measured orientation after query q-1.",
        "Before action step s is the measured orientation after action step s-1.",
    )
    source = source.replace(
        "Run the modified Cell M again, then run M2 on its new run_dir.",
        "Run Cell P again, then run Cell P2 on its new run_dir.",
    )
    source += '''

    # ------------------------------------------------------------------
    # Measured proprio and the state supplied at each chunk boundary
    # ------------------------------------------------------------------
    measured_proprio = np.asarray(
        [record["measured_proprio_before_action"] for record in records],
        dtype=np.float64,
    )
    query_proprio = np.asarray(
        [record["query_proprio_input"] for record in records],
        dtype=np.float64,
    )
    chunk_steps = np.asarray(
        [record["chunk_step"] for record in records], dtype=np.int64
    )
    chunk_start_steps = np.flatnonzero(chunk_steps == 0)
    assert measured_proprio.shape == query_proprio.shape == (len(records), 8)

    proprio_figure, proprio_axes = plt.subplots(
        2, 1, figsize=(15, 9), sharex=True, constrained_layout=True
    )
    proprio_figure.suptitle(
        f"{log_path.parent.name}: live OFT proprioception",
        fontsize=15,
    )
    for joint_index in range(7):
        line = proprio_axes[0].plot(
            queries,
            measured_proprio[:, joint_index],
            linewidth=1.7,
            label=f"measured q{joint_index + 1}",
        )[0]
        proprio_axes[0].scatter(
            chunk_start_steps,
            query_proprio[chunk_start_steps, joint_index],
            color=line.get_color(),
            marker="o",
            s=22,
        )
    proprio_axes[0].set(
        title="Joint positions; circles mark the state supplied at each policy query",
        ylabel="Radians",
    )
    proprio_axes[0].grid(alpha=0.25)
    proprio_axes[0].legend(ncol=4, fontsize=8)

    proprio_axes[1].plot(
        queries,
        measured_proprio[:, 7],
        color="#18a058",
        linewidth=2.2,
        label="Measured before each action",
    )
    proprio_axes[1].scatter(
        chunk_start_steps,
        query_proprio[chunk_start_steps, 7],
        color="#dc3a3e",
        s=30,
        label="OFT query input",
    )
    proprio_axes[1].set(
        title="Measured gripper proprioception",
        xlabel=f"Executed action step ({CONTROL_HORIZON_S:.3f} s each)",
        ylabel="Open fraction",
        ylim=(-0.05, 1.05),
    )
    proprio_axes[1].grid(alpha=0.25)
    proprio_axes[1].legend()

    proprio_output_path = log_path.parent / "closed_loop_proprio.png"
    proprio_figure.savefig(proprio_output_path, dpi=150)
    plt.close(proprio_figure)
    print("Saved:", proprio_output_path)
    display(NotebookImage(filename=str(proprio_output_path)))
'''
    return source


def adapt_live_video(source: str) -> str:
    source = source.replace(
        "# Cell M3: World video with live translation, rotation, and gripper diagrams.\n"
        "# Run Cell M2 immediately before this cell.",
        "# Cell P3: World video with live OFT translation, rotation, and gripper diagrams.\n"
        "# Run Cell P2 immediately before this cell.",
    )
    source = source.replace("Run Cell M2 first", "Run Cell P2 first")
    source = source.replace('source_labels = ("OpenVLA", "Controller", "MuJoCo")',
                            'source_labels = ("OpenVLA-OFT", "Controller", "MuJoCo")')
    source = source.replace("OpenVLA gripper output", "OpenVLA-OFT gripper output")
    source = source.replace(" / query", " / executed action")
    source = source.replace("Policy query (", "Executed action step (")
    source = source.replace(
        "Fixed axes and current-query cursors.",
        "Fixed axes and current-action cursors.",
    )
    source = source.replace(
        "Frame 0 is before query 0.",
        "Frame 0 is before action step 0.",
    )
    source = replace_once(
        source,
        "        if completed:\n"
        "            current_query = completed - 1\n\n"
        "            for cursor in query_cursors:\n"
        "                cursor.set_xdata([current_query, current_query])\n"
        "                cursor.set_visible(True)\n\n"
        "            status = f\"query {current_query:03d}\"\n"
        "        else:\n"
        "            status = \"before query 000\"",
        "        if completed:\n"
        "            current_step = completed - 1\n\n"
        "            for cursor in query_cursors:\n"
        "                cursor.set_xdata([current_step, current_step])\n"
        "                cursor.set_visible(True)\n\n"
        "            current_record = records[current_step]\n"
        "            status = (\n"
        "                f\"action {current_step:03d} | \"\n"
        "                f\"query {current_record['query']:03d} \"\n"
        "                f\"h{current_record['chunk_step']}\"\n"
        "            )\n"
        "        else:\n"
        "            status = \"before action 000\"",
    )
    source = source.replace(
        "# Frame q+1 is the simulated state after query q.",
        "# Frame s+1 is the simulated state after executed action step s.",
    )
    return source


def main() -> None:
    notebook = nbformat.read(TARGET, as_version=4)
    reference = nbformat.read(REFERENCE, as_version=4)

    marker_indices = [
        index
        for index, cell in enumerate(notebook.cells)
        if cell.cell_type == "markdown" and cell.source.strip().startswith(MARKER)
    ]
    if marker_indices:
        notebook.cells = notebook.cells[: marker_indices[0]]

    p0_source = reference.cells[40].source.replace(
        "# Cell M0:", "# Cell P0:", 1
    )
    p0_source = replace_once(
        p0_source,
        "import math\n",
        "import math\nimport numpy as np\n",
    )
    rollout_source = adapt_rollout(reference.cells[41].source)
    diagnostics_source = adapt_diagnostics(reference.cells[42].source)
    live_video_source = adapt_live_video(reference.cells[43].source)

    in_distribution_source = r'''# Cell O: Teacher-forced OFT evaluation on held-out D3 demonstrations.
from datetime import datetime
from pathlib import Path
import json
import subprocess

from IPython.display import Image as NotebookImage
from IPython.display import Video, display

# Evaluate one nominal and one boundary demonstration by default.
TEST_EPISODE_INDICES = [0, 2]
MAX_STEPS_PER_EPISODE = None  # Set a small positive integer for a quick smoke test.
TEST_VIDEO_FPS = 10
DISPLAY_ID_VIDEO_INLINE = True

assert LATEST_OFT_CHECKPOINT is not None, "Run Cell M first."
O_CHECKPOINT_DIR = Path(LATEST_OFT_CHECKPOINT)
O_EVALUATOR = PROJECT_DIR / "openvla_oft_heldout_visual_eval.py"

required_globals = ["OFT_REPO", "DATA_ROOT_DIR", "DATASET_NAME", "OFT_PYTHON", "oft_env"]
missing_globals = [name for name in required_globals if name not in globals()]
assert not missing_globals, "Run Cell F first. Missing: " + ", ".join(missing_globals)

required_checkpoint_files = [
    "config.json",
    "dataset_statistics.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
]
missing_files = [
    name for name in required_checkpoint_files if not (O_CHECKPOINT_DIR / name).is_file()
]
assert not missing_files, "The merged checkpoint is incomplete. Missing: " + ", ".join(missing_files)
assert any(O_CHECKPOINT_DIR.glob("action_head--*checkpoint.pt"))
assert any(O_CHECKPOINT_DIR.glob("proprio_projector--*checkpoint.pt"))
assert O_EVALUATOR.is_file(), f"Evaluator script is missing: {O_EVALUATOR}"
assert TEST_EPISODE_INDICES, "Choose at least one D3 test episode."

O_OUTPUT_DIR = (
    PROJECT_DIR
    / "test_eval_visuals"
    / "oft-d3-in-distribution"
    / datetime.now().strftime("%Y%m%d_%H%M%S")
)
O_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

command = [
    str(OFT_PYTHON),
    str(O_EVALUATOR),
    "--checkpoint", str(O_CHECKPOINT_DIR),
    "--data-root", str(DATA_ROOT_DIR),
    "--dataset-name", DATASET_NAME,
    "--openvla-repo", str(OFT_REPO),
    "--output-dir", str(O_OUTPUT_DIR),
    "--episode-indices", *[str(index) for index in TEST_EPISODE_INDICES],
    "--fps", str(TEST_VIDEO_FPS),
]
if MAX_STEPS_PER_EPISODE is not None:
    command.extend(["--max-steps", str(MAX_STEPS_PER_EPISODE)])

evaluation_env = oft_env({
    "TF_CPP_MIN_LOG_LEVEL": "3",
    "MPLBACKEND": "Agg",
    "MPLCONFIGDIR": "/tmp/openvla_oft_id_matplotlib",
    "WANDB_MODE": "disabled",
})

print("Held-out split: D3 test")
print("Input: third-person RGB + language + measured 8D joint/gripper proprio")
print("Output: 8 future actions x 7 continuous dimensions")
print("Checkpoint:", O_CHECKPOINT_DIR)
print("Output directory:", O_OUTPUT_DIR)
print("Launching OFT evaluator...\n")

process = subprocess.Popen(
    command,
    cwd=str(OFT_REPO),
    env=evaluation_env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert process.stdout is not None
for line in process.stdout:
    print(line, end="")

return_code = process.wait()
if return_code != 0:
    raise RuntimeError(f"Held-out OFT visual evaluation failed with exit code {return_code}.")

summary_path = O_OUTPUT_DIR / "summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8"))
for episode in summary["episodes"]:
    print("\n" + "=" * 78)
    print(
        f"Held-out episode {episode['episode_index']:03d} | "
        f"{episode['evaluated_queries']} valid 8-step chunks | "
        f"phase boundaries {episode['phase_boundaries']}"
    )
    print("Solid lines = test demonstration; dashed lines = OFT horizon-0 prediction.")
    display(NotebookImage(filename=episode["commands_plot"]))
    display(NotebookImage(filename=episode["chunk_plot"]))
    display(NotebookImage(filename=episode["proprio_plot"]))
    display(NotebookImage(filename=episode["contact_sheet"]))
    if DISPLAY_ID_VIDEO_INLINE:
        display(Video(episode["video"], embed=True, html_attributes="controls loop"))
    else:
        print("Video:", episode["video"])

print("\nSaved summary:", summary_path)
print("OPENVLA_OFT_IN_DISTRIBUTION_TEST_COMPLETE")'''

    notebook.cells.extend(
        [
            nbformat.v4.new_markdown_cell(
                "# Testing the fine-tuned model\n\n"
                "These tests use the merged 50,000-step OpenVLA-OFT checkpoint, its continuous action head, "
                "and its proprio projector."
            ),
            nbformat.v4.new_markdown_cell(
                "## 1. In-distribution test\n\n"
                "Teacher-forced evaluation on untouched D3 test demonstrations. Each image is paired with "
                "its measured `[q1..q7, gripper_open_fraction]`, and every predicted `8 x 7` chunk is "
                "compared with the corresponding eight future expert actions."
            ),
            nbformat.v4.new_code_cell(in_distribution_source),
            nbformat.v4.new_markdown_cell(
                "## 2. Out-of-distribution test\n\n"
                "Closed-loop MuJoCo evaluation with cube starts outside the D3 training envelope. The policy "
                "is queried only from live third-person RGB, language, and measured 8D proprio; the full "
                "eight-action chunk is executed before the next query."
            ),
            nbformat.v4.new_code_cell(p0_source),
            nbformat.v4.new_code_cell(rollout_source),
            nbformat.v4.new_code_cell(diagnostics_source),
            nbformat.v4.new_code_cell(live_video_source),
        ]
    )

    nbformat.validate(notebook)
    nbformat.write(notebook, TARGET)
    print(f"Updated {TARGET} with {len(notebook.cells)} cells")


if __name__ == "__main__":
    main()
