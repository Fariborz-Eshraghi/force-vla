# Panda Pick-Place Sim RLDS Dataset

This TFDS/RLDS builder converts the raw MuJoCo Panda pick-place demonstrations produced by
`OpenVLA08_local-1050Ti.ipynb`.

Raw input layout:

```text
<raw_run_dir>/
  manifest.jsonl
  dataset_metadata.json
  train/episode_000000/steps.jsonl
  train/episode_000000/images/agentic/*.jpg
  train/episode_000000/images/third_person/*.jpg
  test/episode_000001/steps.jsonl
  ...
```

Each RLDS episode contains:

- `observation.image`: third-person RGB image, 480x640.
- `observation.wrist_image`: agentic/wrist RGB image, 256x256.
- `observation.state`: `[ee_x, ee_y, ee_z, ee_roll, ee_pitch, ee_yaw, measured_gripper_open_fraction]`.
- `observation.joint_qpos`: 7 Panda arm joint positions.
- `observation.gripper_qpos`: 2 Panda finger joint positions.
- `observation.cube_pose`: cube `[x, y, z, qw, qx, qy, qz]`.
- `observation.target_pose`: target `[x, y, z, qw, qx, qy, qz]`.
- `action`: `[dx, dy, dz, droll, dpitch, dyaw, commanded_gripper_open_fraction]`.
- RLDS fields: `discount`, `reward`, `is_first`, `is_last`, `is_terminal`, `language_instruction`.

The gripper action intentionally uses the commanded gripper opening, not the measured gripper qpos.
Measured gripper values are preserved in the observation/debug fields.
