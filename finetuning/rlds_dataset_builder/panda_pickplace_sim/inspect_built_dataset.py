import os
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds


data_dir = os.environ.get("TFDS_DATA_DIR", r"D:\Origins\Polimi\Thesis\Codes\RLDS_TFDS")
builder = tfds.builder("panda_pickplace_sim", data_dir=data_dir)
print("Dataset:", builder.info.full_name)
print("Splits:", builder.info.splits)

for split in ["train", "test"]:
    ds = tfds.load("panda_pickplace_sim", split=split, data_dir=data_dir)
    for episode in tfds.as_numpy(ds.take(1)):
        steps = list(episode["steps"])
        actions = np.asarray([step["action"] for step in steps], dtype=np.float32)
        print()
        print("split:", split)
        print("num_steps:", len(steps))
        print("image shape:", steps[0]["observation"]["image"].shape)
        print("wrist image shape:", steps[0]["observation"]["wrist_image"].shape)
        print("state shape:", steps[0]["observation"]["state"].shape)
        print("action shape:", actions.shape)
        print("action gripper min/max:", float(actions[:, 6].min()), float(actions[:, 6].max()))
        print("rotation max abs:", np.max(np.abs(actions[:, 3:6]), axis=0))
        print("first instruction:", steps[0]["language_instruction"].decode("utf-8"))
        print("terminal flags:", [bool(steps[0]["is_first"]), bool(steps[-1]["is_last"]), bool(steps[-1]["is_terminal"])])
        break
