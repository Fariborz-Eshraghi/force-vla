#!/usr/bin/env python3
"""Build the focused OpenVLA17 rotation/recovery data notebook."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "OpenVLA17.ipynb"
OUTPUT = ROOT / "OpenVLA17_RotationRecovery_Data.ipynb"


def source_lines(text: str) -> list[str]:
    return text.strip("\n").splitlines(keepends=True)


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source_lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source_lines(text),
    }


def main() -> None:
    original = json.loads(SOURCE.read_text(encoding="utf-8"))
    scene_source = "".join(original["cells"][14]["source"])
    scene_source = scene_source.replace(
        "# Cell A: Rebuild the Panda scene with the working right-finger grasp contact geometry.",
        "# Cell 2: Build the proven contact-correct Panda collection scene.",
    )
    scene_source = scene_source.replace(
        "import importlib.util\n\nif importlib.util.find_spec(\"imageio\") is None:\n\n    pip_install([\"imageio\"])\n\nimport imageio.v2 as imageio\n",
        "import imageio.v2 as imageio\n",
    )
    scene_source = scene_source.replace(
        'PANDA_WITH_DATA_GRASP_XML = PANDA_DIR / "panda_openvla07_lora_data_grasp.xml"',
        'PANDA_WITH_DATA_GRASP_XML = PANDA_DIR / "panda_openvla17_rotation_recovery.xml"',
    )
    scene_source = scene_source.replace(
        'PANDA_XML = PANDA_DIR / "openvla07_lora_data_scene.xml"',
        'PANDA_XML = PANDA_DIR / "openvla17_rotation_recovery_scene.xml"',
    )
    scene_source = scene_source.replace(
        "Run original Cell 3 first.", "Check MENAGERIE_DIR in Cell 1."
    )
    scene_source = scene_source.replace(
        '<mujoco model="openvla07 lora data panda pick place scene">',
        '<mujoco model="openvla17 rotation recovery data scene">',
    )

    cells = [
        markdown(
            '''# OpenVLA17: Rotation and Recovery Dataset Generation

This notebook only creates and validates a new OpenVLA-ready dataset. It contains no fine-tuning or model-evaluation cells.

The dataset has synchronized third-person and wrist images at 10 Hz, measured XYZ and world-frame rotation-delta actions, commanded gripper actions, broader scene randomization, and explicit recovery episodes. `COLLECTION_MODE` supports a smoke run, a 100-demo pilot, and the final 1,000-demo collection. The original `OpenVLA17.ipynb` and the previous dataset are left unchanged.'''
        ),
        code(
            '''# Cell 1: Environment, paths, and lightweight dependency check.
import contextlib
import importlib.util
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path

if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "glfw" if platform.system() == "Windows" else "egl"

required_modules = ["imageio", "imageio_ffmpeg", "mujoco", "numpy", "PIL"]
missing_modules = [name for name in required_modules if importlib.util.find_spec(name) is None]
assert not missing_modules, (
    "Missing packages: " + ", ".join(missing_modules)
    + ". Select the openvla Jupyter kernel before running this notebook."
)

import imageio.v2 as imageio
import imageio_ffmpeg
import mujoco
import numpy as np
from IPython.display import Image as NotebookImage
from IPython.display import Video, display
from PIL import Image

PROJECT_DIR = Path(
    os.environ.get("OPENVLA_PROJECT_DIR", "/home/fariborz/projects/force-vla-colab")
).expanduser().resolve()
MENAGERIE_DIR = PROJECT_DIR / "mujoco_menagerie"
RAW_DATA_ROOT = PROJECT_DIR / "loradata"
RLDS_DATA_ROOT = PROJECT_DIR / "RLDS_TFDS"
BUILDER_DIR = PROJECT_DIR / "rlds_dataset_builder/panda_pickplace_rotation_recovery"
REGISTRATION_SCRIPT = PROJECT_DIR / "openvla_rotation_recovery_setup.py"
PAIRING_VERIFY_SCRIPT = PROJECT_DIR / "openvla_rotation_recovery_verify.py"
OPENVLA_REPO = Path("/home/fariborz/projects/openvla")
OPENVLA_PYTHON = Path("/home/fariborz/miniforge3/envs/openvla/bin/python")
if not OPENVLA_PYTHON.exists():
    OPENVLA_PYTHON = Path(sys.executable)

for path in (PROJECT_DIR, MENAGERIE_DIR, RAW_DATA_ROOT, RLDS_DATA_ROOT, BUILDER_DIR):
    assert path.exists() or path in (RAW_DATA_ROOT, RLDS_DATA_ROOT), f"Missing path: {path}"
RAW_DATA_ROOT.mkdir(parents=True, exist_ok=True)
RLDS_DATA_ROOT.mkdir(parents=True, exist_ok=True)

print("Notebook Python:", sys.executable)
print("OpenVLA Python:", OPENVLA_PYTHON)
print("Project:", PROJECT_DIR)
print("MuJoCo:", mujoco.__version__, "backend:", os.environ["MUJOCO_GL"])
print("Free disk GB:", round(shutil.disk_usage(PROJECT_DIR).free / 1024**3, 1))'''
        ),
        code(scene_source),
        code(
            '''# Cell 3: Scene IDs, quaternion math, and position/pose IK helpers.
AGENT_CAMERA_NAME = "agent_wrist_camera"
TASK_INSTRUCTION = "pick up the red block from the table and place it on the far side of the table"
START_BLOCK_POS = np.array([0.50, 0.00, 0.085], dtype=np.float64)


def require_mj_id(obj_type, name):
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise RuntimeError(f"Missing MuJoCo object {name!r}")
    return obj_id


HAND_BODY_ID = require_mj_id(mujoco.mjtObj.mjOBJ_BODY, "hand")
BLOCK_BODY_ID = require_mj_id(mujoco.mjtObj.mjOBJ_BODY, "red_block")
BLOCK_JOINT_ID = require_mj_id(mujoco.mjtObj.mjOBJ_JOINT, "red_block_freejoint")
BLOCK_QPOS_ADR = model.jnt_qposadr[BLOCK_JOINT_ID]
CAMERA_ID = require_mj_id(mujoco.mjtObj.mjOBJ_CAMERA, AGENT_CAMERA_NAME)

ARM_JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
ARM_JOINT_IDS = [require_mj_id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINT_NAMES]
ARM_QPOS_ADR = [model.jnt_qposadr[joint_id] for joint_id in ARM_JOINT_IDS]
ARM_DOF_ADR = [model.jnt_dofadr[joint_id] for joint_id in ARM_JOINT_IDS]
FINGER_JOINT_NAMES = ["finger_joint1", "finger_joint2"]
FINGER_JOINT_IDS = [
    require_mj_id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in FINGER_JOINT_NAMES
]
FINGER_QPOS_ADR = [model.jnt_qposadr[joint_id] for joint_id in FINGER_JOINT_IDS]

HOME_QPOS = {
    "joint1": 0.0, "joint2": -0.785, "joint3": 0.0, "joint4": -2.356,
    "joint5": 0.0, "joint6": 1.571, "joint7": 0.785,
    "finger_joint1": 0.04, "finger_joint2": 0.04,
}


def quat_normalize(quat):
    quat = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        raise ValueError("Cannot normalize a zero quaternion")
    return quat / norm


def quat_conjugate(quat):
    w, x, y, z = quat_normalize(quat)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quat_multiply(left, right):
    w1, x1, y1, z1 = quat_normalize(left)
    w2, x2, y2, z2 = quat_normalize(right)
    return quat_normalize(np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64))


def quat_from_rotvec(rotvec):
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = rotvec / angle
    return np.array([math.cos(angle / 2.0), *(axis * math.sin(angle / 2.0))])


def quat_apply_world_delta(quat, rotvec_world):
    return quat_multiply(quat_from_rotvec(rotvec_world), quat)


def quat_error_world(target_quat, current_quat):
    error_quat = quat_multiply(target_quat, quat_conjugate(current_quat))
    if error_quat[0] < 0.0:
        error_quat = -error_quat
    vector_norm = float(np.linalg.norm(error_quat[1:]))
    if vector_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vector_norm, float(error_quat[0]))
    return error_quat[1:] / vector_norm * angle


def current_arm_qpos_dict():
    return {
        name: float(data.qpos[address])
        for name, address in zip(ARM_JOINT_NAMES, ARM_QPOS_ADR)
    }


def current_finger_opening_m():
    return float(np.mean(data.qpos[FINGER_QPOS_ADR]))


def current_gripper_command_m():
    for actuator_id in range(model.nu):
        if model.actuator_trntype[actuator_id] == mujoco.mjtTrn.mjTRN_TENDON:
            return float(np.clip(data.ctrl[actuator_id] / 255.0 * 0.04, 0.0, 0.04))
    raise RuntimeError("Panda tendon gripper actuator was not found")


def set_arm_position_targets(joint_targets):
    for actuator_id in range(model.nu):
        if model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        joint_id = model.actuator_trnid[actuator_id, 0]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name not in joint_targets:
            continue
        value = float(joint_targets[name])
        if model.actuator_ctrllimited[actuator_id]:
            value = float(np.clip(value, *model.actuator_ctrlrange[actuator_id]))
        data.ctrl[actuator_id] = value


def set_gripper_opening(opening_m):
    ctrl = float(np.clip(opening_m / 0.04 * 255.0, 0.0, 255.0))
    for actuator_id in range(model.nu):
        if model.actuator_trntype[actuator_id] == mujoco.mjtTrn.mjTRN_TENDON:
            data.ctrl[actuator_id] = ctrl


def get_ee_pose():
    quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, data.xmat[HAND_BODY_ID].copy())
    return {"position": data.xpos[HAND_BODY_ID].copy(), "quat_wxyz": quat_normalize(quat)}


def get_cube_pose():
    quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, data.xmat[BLOCK_BODY_ID].copy())
    return {"position": data.xpos[BLOCK_BODY_ID].copy(), "quat_wxyz": quat_normalize(quat)}


def reset_task_state_randomized(cube_pos, cube_yaw_rad, robot_joint_noise, settle_steps=80):
    mujoco.mj_resetData(model, data)
    data.qvel[:] = 0.0
    for name, nominal in HOME_QPOS.items():
        joint_id = require_mj_id(mujoco.mjtObj.mjOBJ_JOINT, name)
        address = model.jnt_qposadr[joint_id]
        value = float(nominal)
        if name in ARM_JOINT_NAMES:
            value += float(robot_joint_noise.get(name, 0.0))
            value = float(np.clip(value, *model.jnt_range[joint_id]))
        data.qpos[address] = value
    cube_quat = quat_from_rotvec([0.0, 0.0, float(cube_yaw_rad)])
    data.qpos[BLOCK_QPOS_ADR:BLOCK_QPOS_ADR + 7] = np.array([*cube_pos, *cube_quat])
    set_arm_position_targets(current_arm_qpos_dict())
    set_gripper_opening(0.04)
    mujoco.mj_forward(model, data)
    for _ in range(settle_steps):
        set_arm_position_targets(current_arm_qpos_dict())
        set_gripper_opening(0.04)
        mujoco.mj_step(model, data)
    return np.asarray(cube_pos, dtype=np.float64).copy()


def solve_hand_position_ik(target_pos, seed_qpos=None, max_iter=300, tolerance=0.0015):
    target_pos = np.asarray(target_pos, dtype=np.float64)
    if seed_qpos is not None:
        for name, value in seed_qpos.items():
            data.qpos[model.jnt_qposadr[require_mj_id(mujoco.mjtObj.mjOBJ_JOINT, name)]] = value
    mujoco.mj_forward(model, data)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    for _ in range(max_iter):
        error = target_pos - data.xpos[HAND_BODY_ID]
        if np.linalg.norm(error) < tolerance:
            break
        mujoco.mj_jacBody(model, data, jacp, jacr, HAND_BODY_ID)
        jacobian = jacp[:, ARM_DOF_ADR]
        damping = 0.08
        delta_q = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping*damping*np.eye(3), error
        )
        delta_q = np.clip(delta_q, -0.035, 0.035)
        for index, address in enumerate(ARM_QPOS_ADR):
            low, high = model.jnt_range[ARM_JOINT_IDS[index]]
            data.qpos[address] = np.clip(data.qpos[address] + delta_q[index], low, high)
        mujoco.mj_forward(model, data)
    return current_arm_qpos_dict()


def solve_hand_pose_ik(
    target_pos,
    target_quat,
    seed_qpos=None,
    max_iter=450,
    position_tolerance=0.0015,
    orientation_tolerance=np.deg2rad(0.8),
):
    """Iterative 6D damped-least-squares IK using MuJoCo body Jacobians."""
    target_pos = np.asarray(target_pos, dtype=np.float64)
    target_quat = quat_normalize(target_quat)
    if seed_qpos is not None:
        for name, value in seed_qpos.items():
            address = model.jnt_qposadr[require_mj_id(mujoco.mjtObj.mjOBJ_JOINT, name)]
            data.qpos[address] = float(value)
    mujoco.mj_forward(model, data)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    iterations = 0
    for iterations in range(1, max_iter + 1):
        current = get_ee_pose()
        position_error = target_pos - current["position"]
        rotation_error = quat_error_world(target_quat, current["quat_wxyz"])
        if (
            np.linalg.norm(position_error) < position_tolerance
            and np.linalg.norm(rotation_error) < orientation_tolerance
        ):
            break
        mujoco.mj_jacBody(model, data, jacp, jacr, HAND_BODY_ID)
        jacobian = np.vstack([jacp[:, ARM_DOF_ADR], jacr[:, ARM_DOF_ADR]])
        error = np.concatenate([position_error, rotation_error])
        damping = 0.055
        delta_q = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping*damping*np.eye(6), error
        )
        delta_q = np.clip(delta_q, -0.035, 0.035)
        for index, address in enumerate(ARM_QPOS_ADR):
            low, high = model.jnt_range[ARM_JOINT_IDS[index]]
            data.qpos[address] = np.clip(data.qpos[address] + delta_q[index], low, high)
        mujoco.mj_forward(model, data)
    final_pose = get_ee_pose()
    diagnostics = {
        "iterations": int(iterations),
        "position_error_m": float(np.linalg.norm(target_pos - final_pose["position"])),
        "orientation_error_rad": float(
            np.linalg.norm(quat_error_world(target_quat, final_pose["quat_wxyz"]))
        ),
    }
    diagnostics["converged"] = bool(
        diagnostics["position_error_m"] < position_tolerance
        and diagnostics["orientation_error_rad"] < orientation_tolerance
    )
    return current_arm_qpos_dict(), diagnostics


def plan_pose_qpos(target_pos, target_quat):
    saved_qpos, saved_qvel, saved_ctrl = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()
    saved_time = float(data.time)
    try:
        result = solve_hand_pose_ik(
            target_pos, target_quat, seed_qpos=current_arm_qpos_dict()
        )
    finally:
        data.qpos[:] = saved_qpos
        data.qvel[:] = saved_qvel
        data.ctrl[:] = saved_ctrl
        data.time = saved_time
        mujoco.mj_forward(model, data)
    return result


def make_third_person_camera():
    camera = mujoco.MjvCamera()
    camera.distance = 2.2
    camera.azimuth = 135
    camera.elevation = -25
    camera.lookat[:] = np.array([0.55, 0.00, 0.35], dtype=np.float64)
    return camera


reset_task_state_randomized(
    START_BLOCK_POS,
    cube_yaw_rad=0.0,
    robot_joint_noise={name: 0.0 for name in ARM_JOINT_NAMES},
)
print("Hand:", np.round(get_ee_pose()["position"], 4))
print("Pose IK: 6D damped least squares; translation and orientation are both constrained.")'''
        ),
        code(
            '''# Cell 4: Dataset design and collection mode.
# Run smoke first, then pilot, inspect it, and finally select full.
COLLECTION_MODE = "smoke"  # "smoke", "pilot", or "full"
MODE_EPISODE_COUNTS = {"smoke": 12, "pilot": 100, "full": 1000}
TRAIN_FRACTION = 0.90
POLICY_HZ = 10.0

# New wider distribution requested for D1.
CUBE_X_RANGE = (0.470, 0.530)
CUBE_Y_RANGE = (-0.040, 0.040)
TARGET_X_RANGE = (0.700, 0.780)
TARGET_Y_RANGE = (-0.050, 0.050)
ROBOT_JOINT_NOISE_RAD = 0.030
CUBE_YAW_RANGE_DEG = (-15.0, 15.0)

# 70% broad nominal, 20% mid-task recovery, 10% boundary cases.
TRAJECTORY_MODE_WEIGHTS = {
    "nominal": 0.70,
    "recovery_approach": 0.05,
    "recovery_grasp": 0.05,
    "recovery_transport": 0.05,
    "recovery_release": 0.05,
    "boundary": 0.10,
}

# Recovery starts contain explicit errors on every world rotation axis.
# Nominal trajectories retain the proven position-IK joint path; their
# measured quaternions still provide nonzero rotation actions.
RECOVERY_ROTATION_ERROR_DEG = (7.0, 12.0)

IMAGE_FORMAT = "jpg"
JPEG_QUALITY = 95
AGENTIC_IMAGE_SIZE = (256, 256)
THIRD_PERSON_IMAGE_SIZE = (640, 480)
VIDEO_FPS = 10
AGENTIC_VIDEO_SIZE = (640, 640)
THIRD_PERSON_VIDEO_SIZE = (640, 480)
SAVE_VIDEO_FIRST_N = 4 if COLLECTION_MODE != "smoke" else 2

SUCCESS_X_MIN_MARGIN_M = -0.030
SUCCESS_Y_TOLERANCE_M = 0.090
SUCCESS_Z_RANGE_M = (0.070, 0.125)
REQUIRE_SUCCESSFUL_DEMOS = True
MAX_RETRIES_PER_EPISODE = 20
BASE_SEED = 17017

DATASET_NAME = "panda_pickplace_rotation_recovery"
RUN_NAME = "panda_pickplace_rotation_recovery_v1"
RESUME_RUN_DIR = None  # Set this exact path to resume an interrupted run.
if RESUME_RUN_DIR:
    RUN_DIR = Path(RESUME_RUN_DIR).expanduser().resolve()
else:
    RUN_DIR = RAW_DATA_ROOT / f"{RUN_NAME}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
RUN_DIR.mkdir(parents=True, exist_ok=True)

NUM_DEMONSTRATIONS = MODE_EPISODE_COUNTS[COLLECTION_MODE]
if COLLECTION_MODE == "full":
    free_gb = shutil.disk_usage(PROJECT_DIR).free / 1024**3
    assert free_gb >= 22.0, (
        f"Only {free_gb:.1f} GB free. Keep at least 22 GB free for raw images and RLDS output."
    )

GRIPPER_ACTION_CONVENTION = "commanded_open_fraction: 1.0=open, 0.0=closed"
ROTATION_ACTION_CONVENTION = (
    "[droll, dpitch, dyaw] is the shortest world-frame relative rotation vector "
    "from the current measured end-effector quaternion to the next measured quaternion, in radians."
)

print("Collection mode:", COLLECTION_MODE)
print("Requested episodes:", NUM_DEMONSTRATIONS)
train_preview_count = int(NUM_DEMONSTRATIONS * TRAIN_FRACTION)
print("Train/test:", train_preview_count, "/", NUM_DEMONSTRATIONS - train_preview_count)
print("Run directory:", RUN_DIR)
print("IMPORTANT: note this path now; use RESUME_RUN_DIR if collection is interrupted.")'''
        ),
        code(
            '''# Cell 5: Pose-aware expert, recovery trajectory generator, and recorder.
WORKSPACE_LOW = np.array([0.28, -0.16, 0.12], dtype=np.float64)
WORKSPACE_HIGH = np.array([0.84, 0.16, 0.62], dtype=np.float64)


def sample_edge(rng, bounds, edge_fraction=0.20):
    low, high = bounds
    width = high - low
    if rng.random() < 0.5:
        return float(rng.uniform(low, low + edge_fraction * width))
    return float(rng.uniform(high - edge_fraction * width, high))


def sample_episode_randomization(rng, trajectory_mode):
    boundary = trajectory_mode == "boundary"
    sampler = sample_edge if boundary else lambda r, bounds: float(r.uniform(*bounds))
    cube_pos = np.array([
        sampler(rng, CUBE_X_RANGE), sampler(rng, CUBE_Y_RANGE), 0.085
    ], dtype=np.float64)
    target_pos = np.array([
        sampler(rng, TARGET_X_RANGE), sampler(rng, TARGET_Y_RANGE), 0.085
    ], dtype=np.float64)
    if boundary:
        robot_noise = {
            name: float(rng.choice([-1.0, 1.0]) * rng.uniform(0.020, ROBOT_JOINT_NOISE_RAD))
            for name in ARM_JOINT_NAMES
        }
    else:
        robot_noise = {
            name: float(rng.uniform(-ROBOT_JOINT_NOISE_RAD, ROBOT_JOINT_NOISE_RAD))
            for name in ARM_JOINT_NAMES
        }
    cube_yaw_rad = float(np.deg2rad(rng.uniform(*CUBE_YAW_RANGE_DEG)))
    return cube_pos, target_pos, cube_yaw_rad, robot_noise


def build_position_waypoints(cube_pos, target_pos, rng):
    cube_xy = np.asarray(cube_pos[:2], dtype=np.float64)
    target_xy = np.asarray(target_pos[:2], dtype=np.float64)
    return [
        ("home", np.array([0.307, 0.00, 0.590]), 0.04, 0.4),
        ("pregrasp", np.array([*cube_xy, 0.280]), 0.04, 1.5),
        ("grasp", np.array([*cube_xy, 0.180]), 0.04, 1.0),
        ("close_gripper", np.array([*cube_xy, 0.180]), 0.00, 0.8),
        ("lift", np.array([*cube_xy, 0.360]), 0.00, 1.0),
        ("transfer_far_side", np.array([*target_xy, 0.360]), 0.00, 1.5),
        ("place", np.array([*target_xy, 0.180]), 0.00, 1.0),
        ("open_gripper", np.array([*target_xy, 0.180]), 0.04, 0.7),
        ("retreat", np.array([*target_xy, 0.320]), 0.04, 1.0),
    ]


def build_pose_waypoints(cube_pos, target_pos, cube_yaw_rad, robot_noise, rng):
    """Plan the proven joint path and retain its measured pose at each waypoint."""
    position_specs = build_position_waypoints(cube_pos, target_pos, rng)
    reset_task_state_randomized(cube_pos, cube_yaw_rad, robot_noise)
    seed = current_arm_qpos_dict()
    waypoints = []
    for name, target_position, gripper, duration in position_specs:
        seed = solve_hand_position_ik(target_position, seed_qpos=seed)
        pose = get_ee_pose()
        waypoints.append({
            "name": name,
            "target_pos": np.asarray(target_position, dtype=np.float64),
            "target_quat_wxyz": pose["quat_wxyz"].copy(),
            "qpos_target": seed.copy(),
            "gripper_opening": float(gripper),
            "duration_s": float(duration),
            "planning_position_error_m": float(
                np.linalg.norm(target_position - pose["position"])
            ),
        })
    return waypoints


RECOVERY_BASE_INDEX = {
    "recovery_approach": 1,
    "recovery_grasp": 2,
    "recovery_transport": 4,
    "recovery_release": 6,
}


def sample_recovery_error(rng, mode):
    position_ranges = {
        "recovery_approach": (0.025, 0.050, 0.020, 0.045),
        "recovery_grasp": (0.020, 0.040, 0.015, 0.035),
        "recovery_transport": (0.030, 0.055, 0.020, 0.040),
        "recovery_release": (0.025, 0.050, 0.020, 0.045),
    }
    xy_low, xy_high, z_low, z_high = position_ranges[mode]
    direction = rng.normal(size=2)
    direction /= max(float(np.linalg.norm(direction)), 1e-9)
    xy_error = direction * rng.uniform(xy_low, xy_high)
    z_sign = 1.0 if mode in {"recovery_grasp", "recovery_release"} else rng.choice([-1.0, 1.0])
    position_error = np.array([*xy_error, z_sign * rng.uniform(z_low, z_high)])
    magnitudes = rng.uniform(*RECOVERY_ROTATION_ERROR_DEG, size=3)
    rotation_error_deg = magnitudes * rng.choice([-1.0, 1.0], size=3)
    return position_error, rotation_error_deg


def episode_success(final_cube_pos, target_pos):
    final_cube_pos = np.asarray(final_cube_pos, dtype=np.float64)
    target_pos = np.asarray(target_pos, dtype=np.float64)
    return bool(
        final_cube_pos[0] >= target_pos[0] + SUCCESS_X_MIN_MARGIN_M
        and abs(final_cube_pos[1] - target_pos[1]) <= SUCCESS_Y_TOLERANCE_M
        and SUCCESS_Z_RANGE_M[0] <= final_cube_pos[2] <= SUCCESS_Z_RANGE_M[1]
    )


def save_jpg(rgb, path):
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(
        path, quality=JPEG_QUALITY, optimize=True
    )


def render_rgb(renderer, camera):
    renderer.update_scene(data, camera=camera)
    return renderer.render()


def relative_path(path, episode_dir):
    return str(path.resolve().relative_to(episode_dir.resolve())).replace(chr(92), "/")


def smooth_move(qpos_target, gripper_target, duration_s, sample_callback=None):
    start_qpos = current_arm_qpos_dict()
    # Carry forward the controller command, not the measured finger gap.
    # During a successful grasp the cube keeps the measured fingers apart even
    # though the commanded opening must remain zero.
    start_gripper = current_gripper_command_m()
    physics_steps = max(1, int(round(duration_s / model.opt.timestep)))
    sample_dt = 1.0 / POLICY_HZ
    elapsed = 0.0
    next_sample = sample_dt
    for low_step in range(physics_steps):
        alpha = (low_step + 1) / physics_steps
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        command = {
            name: (1.0 - alpha) * start_qpos[name] + alpha * qpos_target[name]
            for name in ARM_JOINT_NAMES
        }
        gripper = (1.0 - alpha) * start_gripper + alpha * gripper_target
        set_arm_position_targets(command)
        set_gripper_opening(gripper)
        mujoco.mj_step(model, data)
        elapsed += float(model.opt.timestep)
        if sample_callback is not None and elapsed + 1e-9 >= next_sample:
            sample_callback(gripper)
            next_sample += sample_dt


def move_to_pose_waypoint(waypoint, sample_callback=None):
    qpos_target, diagnostics = plan_pose_qpos(
        waypoint["target_pos"], waypoint["target_quat_wxyz"]
    )
    if not diagnostics["converged"]:
        raise RuntimeError(
            f"Pose IK failed for {waypoint['name']}: {diagnostics}"
        )
    smooth_move(
        qpos_target,
        waypoint["gripper_opening"],
        waypoint["duration_s"],
        sample_callback=sample_callback,
    )
    return {"control": "pose_aware_damped_least_squares", **diagnostics}


def collect_one_episode(episode_id, split, seed, trajectory_mode):
    rng = np.random.default_rng(seed)
    cube_pos, target_pos, cube_yaw_rad, robot_noise = sample_episode_randomization(
        rng, trajectory_mode
    )
    waypoints = build_pose_waypoints(
        cube_pos, target_pos, cube_yaw_rad, robot_noise, rng
    )

    episode_dir = RUN_DIR / split / f"episode_{episode_id:06d}"
    if episode_dir.exists():
        shutil.rmtree(episode_dir)
    wrist_dir = episode_dir / "images/agentic"
    third_dir = episode_dir / "images/third_person"
    wrist_dir.mkdir(parents=True)
    third_dir.mkdir(parents=True)

    wrist_renderer = mujoco.Renderer(
        model, height=AGENTIC_IMAGE_SIZE[1], width=AGENTIC_IMAGE_SIZE[0]
    )
    third_renderer = mujoco.Renderer(
        model, height=THIRD_PERSON_IMAGE_SIZE[1], width=THIRD_PERSON_IMAGE_SIZE[0]
    )
    third_camera = make_third_person_camera()

    save_video = episode_id < SAVE_VIDEO_FIRST_N
    video_writers = {}
    video_renderers = {}
    if save_video:
        video_dir = episode_dir / "videos"
        video_dir.mkdir(parents=True)
        video_writers = {
            "agentic": imageio.get_writer(video_dir / "agentic.mp4", fps=VIDEO_FPS, codec="libx264", quality=8),
            "third_person": imageio.get_writer(video_dir / "third_person.mp4", fps=VIDEO_FPS, codec="libx264", quality=8),
        }
        video_renderers = {
            "agentic": mujoco.Renderer(model, height=AGENTIC_VIDEO_SIZE[1], width=AGENTIC_VIDEO_SIZE[0]),
            "third_person": mujoco.Renderer(model, height=THIRD_PERSON_VIDEO_SIZE[1], width=THIRD_PERSON_VIDEO_SIZE[0]),
        }

    snapshots = []
    qpos_samples = []
    phase_holder = {"name": "start"}
    recovery_metadata = None

    def capture(commanded_gripper_opening):
        step_id = len(snapshots)
        wrist_path = wrist_dir / f"step_{step_id:06d}.{IMAGE_FORMAT}"
        third_path = third_dir / f"step_{step_id:06d}.{IMAGE_FORMAT}"
        save_jpg(render_rgb(wrist_renderer, AGENT_CAMERA_NAME), wrist_path)
        save_jpg(render_rgb(third_renderer, third_camera), third_path)
        if save_video:
            video_writers["agentic"].append_data(
                render_rgb(video_renderers["agentic"], AGENT_CAMERA_NAME)
            )
            video_writers["third_person"].append_data(
                render_rgb(video_renderers["third_person"], third_camera)
            )
        ee_pose, cube_pose = get_ee_pose(), get_cube_pose()
        snapshots.append({
            "episode_id": int(episode_id),
            "step_id": int(step_id),
            "time_s": float(step_id / POLICY_HZ),
            "phase": phase_holder["name"],
            "trajectory_mode": trajectory_mode,
            "image_before_action": {
                "agentic": relative_path(wrist_path, episode_dir),
                "third_person": relative_path(third_path, episode_dir),
            },
            "language_instruction": TASK_INSTRUCTION,
            "end_effector_pose": {
                "position": ee_pose["position"].astype(float).tolist(),
                "quat_wxyz": ee_pose["quat_wxyz"].astype(float).tolist(),
            },
            "joint_qpos": {
                name: float(data.qpos[address])
                for name, address in zip(ARM_JOINT_NAMES, ARM_QPOS_ADR)
            },
            "gripper_qpos": {
                name: float(data.qpos[address])
                for name, address in zip(FINGER_JOINT_NAMES, FINGER_QPOS_ADR)
            },
            "cube_pose": {
                "position": cube_pose["position"].astype(float).tolist(),
                "quat_wxyz": cube_pose["quat_wxyz"].astype(float).tolist(),
            },
            "target_corner_pose": {
                "position": target_pos.astype(float).tolist(),
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "camera_name": {
                "agentic": AGENT_CAMERA_NAME,
                "third_person": "free_camera_az135_el-25",
            },
            "random_seed": int(seed),
            "commanded_gripper_open_fraction": float(
                np.clip(commanded_gripper_opening / 0.04, 0.0, 1.0)
            ),
            "measured_gripper_open_fraction": float(
                np.clip(current_finger_opening_m() / 0.04, 0.0, 1.0)
            ),
        })
        qpos_samples.append(data.qpos.copy())

    try:
        reset_task_state_randomized(cube_pos, cube_yaw_rad, robot_noise)

        # Place the robot at the first reachable home target without recording setup motion.
        smooth_move(
            waypoints[0]["qpos_target"], 0.04, waypoints[0]["duration_s"]
        )

        start_index = 1
        if trajectory_mode.startswith("recovery_"):
            base_index = RECOVERY_BASE_INDEX[trajectory_mode]
            for waypoint in waypoints[1:base_index + 1]:
                move_to_pose_waypoint(waypoint)

            base = waypoints[base_index]
            position_error, rotation_error_deg = sample_recovery_error(
                rng, trajectory_mode
            )
            wrong_position = np.clip(
                base["target_pos"] + position_error, WORKSPACE_LOW, WORKSPACE_HIGH
            )
            wrong_quat = quat_apply_world_delta(
                base["target_quat_wxyz"], np.deg2rad(rotation_error_deg)
            )
            wrong_qpos, wrong_ik = plan_pose_qpos(wrong_position, wrong_quat)
            if not wrong_ik["converged"]:
                raise RuntimeError(f"Recovery perturbation IK failed: {wrong_ik}")
            smooth_move(
                wrong_qpos,
                base["gripper_opening"],
                0.7,
            )
            recovery_metadata = {
                "phase": base["name"],
                "position_error_m": position_error.astype(float).tolist(),
                "rotation_error_deg": rotation_error_deg.astype(float).tolist(),
                "started_from_perturbed_state": True,
                "perturbation_motion_recorded": False,
            }
            start_index = base_index
            phase_holder["name"] = f"recover_{base['name']}"
        else:
            phase_holder["name"] = "start"

        capture(current_finger_opening_m())
        ik_diagnostics = []
        for index, waypoint in enumerate(waypoints[start_index:], start=start_index):
            phase_holder["name"] = (
                f"recover_{waypoint['name']}"
                if recovery_metadata is not None and index == start_index
                else waypoint["name"]
            )
            diagnostics = move_to_pose_waypoint(waypoint, sample_callback=capture)
            ik_diagnostics.append({"name": phase_holder["name"], **diagnostics})

        final_cube_pos = data.xpos[BLOCK_BODY_ID].copy()
        success = episode_success(final_cube_pos, target_pos)
        if len(snapshots) < 2:
            raise RuntimeError("Episode produced fewer than two recorded states")

        actions = []
        for index, snapshot in enumerate(snapshots):
            if index + 1 < len(snapshots):
                next_snapshot = snapshots[index + 1]
                current_pos = np.asarray(snapshot["end_effector_pose"]["position"])
                next_pos = np.asarray(next_snapshot["end_effector_pose"]["position"])
                current_quat = np.asarray(snapshot["end_effector_pose"]["quat_wxyz"])
                next_quat = np.asarray(next_snapshot["end_effector_pose"]["quat_wxyz"])
                delta_pos = next_pos - current_pos
                delta_rotation = quat_error_world(next_quat, current_quat)
                gripper = float(next_snapshot["commanded_gripper_open_fraction"])
            else:
                delta_pos = np.zeros(3, dtype=np.float64)
                delta_rotation = np.zeros(3, dtype=np.float64)
                gripper = float(snapshot["commanded_gripper_open_fraction"])
            actions.append(np.array([*delta_pos, *delta_rotation, gripper], dtype=np.float64))

        steps_path = episode_dir / "steps.jsonl"
        with steps_path.open("w", encoding="utf-8") as handle:
            for index, (snapshot, action) in enumerate(zip(snapshots, actions)):
                row = dict(snapshot)
                row["action"] = action.astype(float).tolist()
                row["done"] = bool(index == len(snapshots) - 1)
                row["success"] = bool(success) if row["done"] else None
                row["control_source"] = "pose_aware_scripted_expert"
                handle.write(json.dumps(row) + "\\n")

        action_array = np.asarray(actions, dtype=np.float64)
        np.savez_compressed(
            episode_dir / "trajectory_arrays.npz",
            qpos=np.asarray(qpos_samples, dtype=np.float64),
            actions=action_array,
            final_cube_pos=final_cube_pos,
            target_pos=target_pos,
            cube_start_pos=cube_pos,
        )
        metadata = {
            "episode_id": int(episode_id),
            "split": split,
            "seed": int(seed),
            "success": bool(success),
            "num_steps": int(len(snapshots)),
            "policy_hz": float(POLICY_HZ),
            "trajectory_mode": trajectory_mode,
            "recovery": recovery_metadata,
            "language_instruction": TASK_INSTRUCTION,
            "action_format": "[dx, dy, dz, droll, dpitch, dyaw, gripper]",
            "rotation_action_convention": ROTATION_ACTION_CONVENTION,
            "gripper_action_convention": GRIPPER_ACTION_CONVENTION,
            "cube_start_position": cube_pos.astype(float).tolist(),
            "cube_start_yaw_deg": float(np.rad2deg(cube_yaw_rad)),
            "target_corner_position": target_pos.astype(float).tolist(),
            "robot_joint_noise_rad": robot_noise,
            "final_cube_position": final_cube_pos.astype(float).tolist(),
            "rotation_abs_max_rad": np.max(np.abs(action_array[:, 3:6]), axis=0).tolist(),
            "ik_diagnostics": ik_diagnostics,
            "waypoints": [
                {
                    "name": waypoint["name"],
                    "target_pos": waypoint["target_pos"].astype(float).tolist(),
                    "target_quat_wxyz": waypoint["target_quat_wxyz"].astype(float).tolist(),
                    "planning_position_error_m": waypoint["planning_position_error_m"],
                    "gripper_opening": waypoint["gripper_opening"],
                    "duration_s": waypoint["duration_s"],
                }
                for waypoint in waypoints
            ],
            "video_saved": bool(save_video),
            "scene_xml": str(PANDA_XML),
        }
        (episode_dir / "episode_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return metadata
    finally:
        for writer in video_writers.values():
            writer.close()
        for renderer in [wrist_renderer, third_renderer, *video_renderers.values()]:
            renderer.close()


def allocate_modes(count):
    names = list(TRAJECTORY_MODE_WEIGHTS)
    raw = np.asarray([TRAJECTORY_MODE_WEIGHTS[name] * count for name in names])
    counts = np.floor(raw).astype(int)
    for index in np.argsort(-(raw - counts))[: count - int(counts.sum())]:
        counts[index] += 1
    return {name: int(value) for name, value in zip(names, counts)}


def build_episode_schedule(total):
    train_count = int(total * TRAIN_FRACTION)
    train_count = min(max(1, train_count), total - 1)
    if total == MODE_EPISODE_COUNTS["smoke"]:
        train_modes = [
            "nominal", "nominal", "nominal", "nominal", "nominal",
            "boundary",
            "recovery_approach", "recovery_grasp",
            "recovery_transport", "recovery_release",
        ]
        test_modes = ["nominal", "boundary"]
        assert len(train_modes) == train_count
        assert len(test_modes) == total - train_count
        schedule_rng = np.random.default_rng(BASE_SEED)
        schedule_rng.shuffle(train_modes)
        schedule_rng.shuffle(test_modes)
        schedule = [
            *({"split": "train", "trajectory_mode": mode} for mode in train_modes),
            *({"split": "test", "trajectory_mode": mode} for mode in test_modes),
        ]
        for episode_id, item in enumerate(schedule):
            item["episode_id"] = episode_id
        return schedule

    schedule = []
    schedule_rng = np.random.default_rng(BASE_SEED)
    for split, count in (("train", train_count), ("test", total - train_count)):
        modes = []
        for mode, mode_count in allocate_modes(count).items():
            modes.extend([mode] * mode_count)
        schedule_rng.shuffle(modes)
        schedule.extend({"split": split, "trajectory_mode": mode} for mode in modes)
    for episode_id, item in enumerate(schedule):
        item["episode_id"] = episode_id
    return schedule


def write_progress(rows, complete=False):
    with (RUN_DIR / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\\n")
    metadata = {
        "dataset_name": DATASET_NAME,
        "run_dir": str(RUN_DIR),
        "collection_mode": COLLECTION_MODE,
        "requested_episodes": NUM_DEMONSTRATIONS,
        "completed_episodes": len(rows),
        "complete": bool(complete),
        "policy_hz": POLICY_HZ,
        "train_fraction": TRAIN_FRACTION,
        "trajectory_mode_weights": TRAJECTORY_MODE_WEIGHTS,
        "action_format": "[dx, dy, dz, droll, dpitch, dyaw, gripper]",
        "rotation_action_convention": ROTATION_ACTION_CONVENTION,
        "gripper_action_convention": GRIPPER_ACTION_CONVENTION,
        "ready_for_rlds_builder": bool(complete),
    }
    (RUN_DIR / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def collect_dataset():
    schedule = build_episode_schedule(NUM_DEMONSTRATIONS)
    manifest_rows = []
    for item in schedule:
        episode_id = item["episode_id"]
        split = item["split"]
        trajectory_mode = item["trajectory_mode"]
        episode_dir = RUN_DIR / split / f"episode_{episode_id:06d}"
        metadata_path = episode_dir / "episode_metadata.json"
        if metadata_path.exists():
            existing = json.loads(metadata_path.read_text(encoding="utf-8"))
            if existing.get("success") and existing.get("trajectory_mode") == trajectory_mode:
                print(f"Skipping completed episode {episode_id:06d}")
                metadata = existing
            else:
                shutil.rmtree(episode_dir)
                metadata = None
        else:
            metadata = None

        for retry in range(MAX_RETRIES_PER_EPISODE):
            if metadata is not None:
                break
            seed = BASE_SEED + episode_id * 100 + retry
            print(
                f"\\nEpisode {episode_id + 1}/{NUM_DEMONSTRATIONS} "
                f"id={episode_id:06d} split={split} mode={trajectory_mode} retry={retry} seed={seed}"
            )
            try:
                candidate = collect_one_episode(
                    episode_id, split, seed, trajectory_mode
                )
            except Exception as exc:
                print("Attempt failed:", repr(exc))
                candidate = None
            if candidate is not None and (
                candidate["success"] or not REQUIRE_SUCCESSFUL_DEMOS
            ):
                candidate["collection_retry"] = int(retry)
                (episode_dir / "episode_metadata.json").write_text(
                    json.dumps(candidate, indent=2), encoding="utf-8"
                )
                metadata = candidate
            else:
                print("Rejected unsuccessful episode")
                if episode_dir.exists():
                    shutil.rmtree(episode_dir)

        if metadata is None:
            write_progress(manifest_rows, complete=False)
            raise RuntimeError(
                f"Episode {episode_id} ({trajectory_mode}) failed after "
                f"{MAX_RETRIES_PER_EPISODE} retries. Resume after inspecting the printed failure."
            )

        row = {
            "episode_id": episode_id,
            "split": split,
            "trajectory_mode": trajectory_mode,
            "episode_dir": f"{split}/episode_{episode_id:06d}",
            "success": bool(metadata["success"]),
            "num_steps": int(metadata["num_steps"]),
            "seed": int(metadata["seed"]),
            "collection_retry": int(metadata.get("collection_retry", 0)),
        }
        manifest_rows.append(row)
        write_progress(manifest_rows, complete=False)
        print(
            "Accepted:", trajectory_mode,
            "steps=", metadata["num_steps"],
            "rotation max deg=", np.round(np.rad2deg(metadata["rotation_abs_max_rad"]), 3),
        )

    write_progress(manifest_rows, complete=True)
    print("\\nCOLLECTION_COMPLETE", RUN_DIR)
    return manifest_rows'''
        ),
        code(
            '''# Cell 6: Run or resume raw collection.
# Long full runs should use a Jupyter server started inside tmux.
manifest_rows = collect_dataset()
print("Collected:", len(manifest_rows))
print("Split counts:", Counter(row["split"] for row in manifest_rows))
print("Mode counts:", Counter(row["trajectory_mode"] for row in manifest_rows))
print("Raw dataset:", RUN_DIR)

first = manifest_rows[0]
first_dir = RUN_DIR / first["episode_dir"]
preview = sorted((first_dir / "images/third_person").glob("*.jpg"))
if preview:
    display(NotebookImage(filename=str(preview[len(preview) // 2])))
video = first_dir / "videos/third_person.mp4"
if video.exists():
    display(Video(str(video), embed=False, width=640))'''
        ),
        code(
            '''# Cell 7: Validate raw structure, splits, recovery quotas, and rotation coverage.
def validate_raw_dataset(run_dir):
    metadata = json.loads((run_dir / "dataset_metadata.json").read_text())
    assert metadata["complete"], "Collection is incomplete; resume Cell 6 first."
    manifest = [
        json.loads(line)
        for line in (run_dir / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(manifest) == NUM_DEMONSTRATIONS
    assert len({row["episode_id"] for row in manifest}) == len(manifest)
    expected_schedule = build_episode_schedule(NUM_DEMONSTRATIONS)
    expected = Counter((row["split"], row["trajectory_mode"]) for row in expected_schedule)
    actual = Counter((row["split"], row["trajectory_mode"]) for row in manifest)
    assert actual == expected, f"Schedule mismatch: expected {expected}, got {actual}"

    action_chunks = []
    recovery_count = 0
    step_counts = []
    for row in manifest:
        episode_dir = run_dir / row["episode_dir"]
        episode_metadata = json.loads((episode_dir / "episode_metadata.json").read_text())
        rows = [
            json.loads(line)
            for line in (episode_dir / "steps.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert rows and len(rows) == episode_metadata["num_steps"]
        actions = np.asarray([step["action"] for step in rows], dtype=np.float64)
        assert actions.shape == (len(rows), 7) and np.isfinite(actions).all()
        assert np.allclose(actions[-1, :6], 0.0)
        assert np.all((actions[:, 6] >= 0.0) & (actions[:, 6] <= 1.0))
        assert np.max(np.abs(actions[:, :3])) < 0.08
        assert np.max(np.linalg.norm(actions[:, 3:6], axis=1)) < np.deg2rad(20.0)
        for sample in (rows[0], rows[len(rows) // 2], rows[-1]):
            for view in ("agentic", "third_person"):
                assert (episode_dir / sample["image_before_action"][view]).is_file()
            quat = np.asarray(sample["end_effector_pose"]["quat_wxyz"])
            assert abs(np.linalg.norm(quat) - 1.0) < 1e-5
        if row["trajectory_mode"].startswith("recovery_"):
            recovery = episode_metadata["recovery"]
            assert recovery["started_from_perturbed_state"]
            assert recovery["perturbation_motion_recorded"] is False
            assert np.linalg.norm(recovery["position_error_m"]) >= 0.02
            assert np.all(np.abs(recovery["rotation_error_deg"]) >= 7.0)
            recovery_count += 1
        action_chunks.append(actions)
        step_counts.append(len(rows))

    all_actions = np.concatenate(action_chunks, axis=0)
    rotation_abs_max = np.max(np.abs(all_actions[:, 3:6]), axis=0)
    rotation_std = np.std(all_actions[:, 3:6], axis=0)
    rotation_nonzero = np.mean(np.abs(all_actions[:, 3:6]) > 1e-5, axis=0)
    assert np.all(rotation_abs_max > np.deg2rad(0.25)), rotation_abs_max
    assert np.all(rotation_std > 1e-4), rotation_std
    assert np.all(rotation_nonzero > 0.05), rotation_nonzero
    assert recovery_count == sum(
        row["trajectory_mode"].startswith("recovery_") for row in manifest
    )

    report = {
        "episodes": len(manifest),
        "train_test": dict(Counter(row["split"] for row in manifest)),
        "trajectory_modes": dict(Counter(row["trajectory_mode"] for row in manifest)),
        "steps_total": int(sum(step_counts)),
        "collection_retry_mean_max": [
            float(np.mean([row.get("collection_retry", 0) for row in manifest])),
            int(max(row.get("collection_retry", 0) for row in manifest)),
        ],
        "steps_min_mean_max": [
            int(min(step_counts)), float(np.mean(step_counts)), int(max(step_counts))
        ],
        "rotation_abs_max_deg": np.rad2deg(rotation_abs_max).tolist(),
        "rotation_std_deg": np.rad2deg(rotation_std).tolist(),
        "rotation_nonzero_fraction": rotation_nonzero.tolist(),
    }
    (run_dir / "raw_validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print("RAW_ROTATION_RECOVERY_DATA_VERIFIED")
    return report


raw_validation_report = validate_raw_dataset(RUN_DIR)'''
        ),
        markdown(
            '''## RLDS/TFDS Build and OpenVLA Registration

Run the remaining cells only after Cell 7 prints `RAW_ROTATION_RECOVERY_DATA_VERIFIED`. Building TFRecords duplicates the encoded image storage, so keep at least 10 GB free after raw collection.'''
        ),
        code(
            '''# Cell 8: Build the new RLDS/TFDS dataset from this exact raw run.
assert "raw_validation_report" in globals(), "Run Cell 7 first."
assert BUILDER_DIR.is_dir(), f"Missing builder: {BUILDER_DIR}"
assert (BUILDER_DIR / "panda_pickplace_rotation_recovery_dataset_builder.py").is_file()

build_env = os.environ.copy()
build_env["PANDA_ROTATION_RECOVERY_RAW_DIR"] = str(RUN_DIR)
build_env["TF_CPP_MIN_LOG_LEVEL"] = "3"
build_command = [
    str(OPENVLA_PYTHON), "-m", "tensorflow_datasets.scripts.cli.main",
    "build", "--data_dir", str(RLDS_DATA_ROOT), "--overwrite",
]
print("$", " ".join(shlex.quote(part) for part in build_command))
build_result = subprocess.run(
    build_command,
    cwd=str(BUILDER_DIR),
    env=build_env,
    text=True,
)
assert build_result.returncode == 0, f"TFDS build failed: {build_result.returncode}"
print("RLDS dataset:", RLDS_DATA_ROOT / DATASET_NAME / "1.0.0")'''
        ),
        code(
            '''# Cell 9: Retrieve the built train/test splits and prove rotations survived conversion.
verify_command = [
    str(OPENVLA_PYTHON),
    str(BUILDER_DIR / "verify_rlds_retrieval.py"),
    "--data-dir", str(RLDS_DATA_ROOT),
]
verify_result = subprocess.run(
    verify_command,
    env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"},
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
print(verify_result.stdout)
assert verify_result.returncode == 0
assert "ROTATION_RECOVERY_RLDS_VERIFIED" in verify_result.stdout
RLDS_VERIFIED = True'''
        ),
        code(
            '''# Cell 10: Register paired views under a new OpenVLA dataset name and verify it.
assert globals().get("RLDS_VERIFIED", False), "Run Cell 9 first."
assert OPENVLA_REPO.is_dir(), f"Missing OpenVLA checkout: {OPENVLA_REPO}"
assert REGISTRATION_SCRIPT.is_file(), f"Missing registration helper: {REGISTRATION_SCRIPT}"

registration = subprocess.run(
    [str(OPENVLA_PYTHON), str(REGISTRATION_SCRIPT), "--repo", str(OPENVLA_REPO)],
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
print(registration.stdout)
assert registration.returncode == 0
assert "ROTATION_RECOVERY_REGISTRATION_INSTALLED" in registration.stdout

probe = r"""
import inspect
import sys
sys.path.insert(0, __REPO__)
from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS
from prismatic.vla.datasets.rlds.oxe.mixtures import OXE_NAMED_MIXTURES
from prismatic.vla.datasets.rlds.oxe.transforms import OXE_STANDARDIZATION_TRANSFORMS

name = __NAME__
config = OXE_DATASET_CONFIGS[name]
transform = OXE_STANDARDIZATION_TRANSFORMS[name]
source = inspect.getsource(transform)
assert config["image_obs_keys"]["primary"] == "image"
assert "tf.stack([third_person, wrist]" in source
assert "tf.repeat(action, repeats=2" in source
assert OXE_NAMED_MIXTURES[name] == [(name, 1.0)]
print("Config:", config)
print("Mixture:", OXE_NAMED_MIXTURES[name])
print("OPENVLA_ROTATION_RECOVERY_REGISTRATION_VERIFIED")
"""
probe = probe.replace("__REPO__", repr(str(OPENVLA_REPO)))
probe = probe.replace("__NAME__", repr(DATASET_NAME))
probe_result = subprocess.run(
    [str(OPENVLA_PYTHON), "-c", probe],
    env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"},
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
print(probe_result.stdout)
assert probe_result.returncode == 0
assert "OPENVLA_ROTATION_RECOVERY_REGISTRATION_VERIFIED" in probe_result.stdout

pairing_result = subprocess.run(
    [
        str(OPENVLA_PYTHON), str(PAIRING_VERIFY_SCRIPT),
        "--repo", str(OPENVLA_REPO),
        "--data-root", str(RLDS_DATA_ROOT),
        "--dataset-name", DATASET_NAME,
    ],
    env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"},
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
print(pairing_result.stdout)
assert pairing_result.returncode == 0
assert "OPENVLA_ROTATION_RECOVERY_PAIRING_VERIFIED" in pairing_result.stdout

print("\\nDATASET_READY_FOR_OPENVLA_FINE_TUNING")
print("Dataset name:", DATASET_NAME)
print("RLDS root:", RLDS_DATA_ROOT)
print("Raw source:", RUN_DIR)'''
        ),
        markdown(
            '''## Finished

The new dataset is ready when Cell 10 prints `DATASET_READY_FOR_OPENVLA_FINE_TUNING`.

For a full collection, first complete and inspect `COLLECTION_MODE = "pilot"`. Then restart from Cell 4 with `COLLECTION_MODE = "full"`, leave `RESUME_RUN_DIR = None`, and run Cells 4–10. If collection is interrupted, put the printed full-run directory into `RESUME_RUN_DIR` and rerun Cells 4–10. Fine-tuning is intentionally kept out of this notebook.'''
        ),
    ]

    notebook = {
        "cells": cells,
        "metadata": original.get("metadata", {}),
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUTPUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
