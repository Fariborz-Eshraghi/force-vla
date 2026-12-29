#!/usr/bin/env python3
"""Run a one-chunk smoke test of the OFT OOD notebook cells."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))  # find the project folder
from paths import OLD_VERSIONS_DIR, MODELS_DIR, PROJECT_DIR  # noqa: E402

import json
from pathlib import Path

import imageio.v2 as imageio


ROOT = PROJECT_DIR
NOTEBOOK = OLD_VERSIONS_DIR / "OpenVLA23_OFT.ipynb"
CHECKPOINT = MODELS_DIR / (
    "openvla_oft_d3_runs/"
    "openvla-7b+panda_pickplace_d3+b8+lr-0.0005+lora-r32+dropout-0.0--"
    "image_aug--panda-d3-joint-proprio-oft-full--50000_chkpt"
)


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Smoke-test override did not match exactly once: {old!r}")
    return source.replace(old, new, 1)


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace: dict[str, object] = {"__name__": "__main__"}

    def execute_cell(index: int) -> None:
        source = "".join(notebook["cells"][index].get("source", []))
        exec(compile(source, f"OpenVLA23_OFT.ipynb cell {index}", "exec"), namespace)

    for index in (2, 3, 4, 14, 15, 16, 20, 37):
        execute_cell(index)

    namespace["LATEST_OFT_CHECKPOINT"] = CHECKPOINT
    rollout_source = "".join(notebook["cells"][38]["source"])
    rollout_source = replace_once(
        rollout_source,
        "MAX_EXECUTED_ACTIONS = 150  # 15 simulated seconds at the D3 10 Hz control rate.",
        "MAX_EXECUTED_ACTIONS = 8  # Runtime smoke test override.",
    )
    rollout_source = replace_once(
        rollout_source,
        "ACTIONS_PER_CHUNK = 8  # Execute the complete OFT chunk before the next observation.",
        "ACTIONS_PER_CHUNK = 8  # Runtime smoke test override.",
    )
    rollout_source = replace_once(
        rollout_source,
        "DISPLAY_ROLLOUT_VIDEOS = True",
        "DISPLAY_ROLLOUT_VIDEOS = False",
    )
    exec(
        compile(rollout_source, "OpenVLA23_OFT.ipynb cell 38 smoke", "exec"),
        namespace,
    )
    execute_cell(39)
    execute_cell(40)

    run_dir = Path(namespace["run_dir"])
    log_path = run_dir / "rollout_000" / "closed_loop_log.json"
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    assert len(payload["policy_queries"]) == 1
    assert len(payload["policy_queries"][0]["predicted_action_chunk"]) == 8
    assert len(payload["policy_queries"][0]["proprio_input"]) == 8
    assert len(payload["records"]) == 8
    assert [record["chunk_step"] for record in payload["records"]] == list(range(8))
    assert all(
        len(record["measured_proprio_before_action"]) == 8
        for record in payload["records"]
    )

    required_outputs = (
        "world.mp4",
        "wrist.mp4",
        "grasp_front.mp4",
        "grasp_corner_low.mp4",
        "closed_loop_command_comparison.png",
        "closed_loop_proprio.png",
        "world_with_live_diagnostics.mp4",
    )
    for name in required_outputs:
        output = log_path.parent / name
        assert output.is_file() and output.stat().st_size > 0, output

    reader = imageio.get_reader(str(log_path.parent / "world_with_live_diagnostics.mp4"))
    try:
        frame = reader.get_data(0)
        assert frame.ndim == 3 and frame.shape[2] == 3 and frame.size > 0
    finally:
        reader.close()

    print("OPENVLA23_OFT_OOD_NOTEBOOK_CELLS_SMOKE_VERIFIED")
    print("Smoke output:", run_dir)


if __name__ == "__main__":
    main()
