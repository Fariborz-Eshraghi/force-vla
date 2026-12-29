# OpenVLA Notebook Workflow with tmux

Use this when running the OpenVLA notebooks from VS Code Remote-SSH and you want the Jupyter server and notebook kernel to survive a VS Code disconnect.

Important: tmux can only protect work that starts inside tmux. If a notebook cell is already running on a normal VS Code-started kernel, you cannot move that running cell into tmux afterward. Save the notebook, stop the current cell, start Jupyter inside tmux, then reconnect the notebook to that server.

## Project Values

Current workspace:

```bash
/home/fariborz/projects/force-vla
```

Current OpenVLA repo used by the training cells:

```bash
/home/fariborz/projects/force-vla/external/openvla
```

Notebook kernel environment:

```bash
openvla
```

Dedicated OpenVLA Python used by Cell F and Cell K:

```bash
/home/fariborz/miniforge3/envs/openvla/bin/python
```

Current main notebook:

```bash
openvla_old_versions/OpenVLA14_multiview.ipynb
```

The same tmux/Jupyter pattern also applies to `OpenVLA13_multiview.ipynb`, `OpenVLA12_5090.ipynb`, and the older `OpenVLA*_5090.ipynb` notebooks as long as you select the `openvla` kernel from the tmux-launched Jupyter server.

Key training paths from `openvla_old_versions/OpenVLA14_multiview.ipynb`:

```bash
data/RLDS_TFDS/panda_pickplace_sim
models/openvla_lora_runs
models/openvla_lora_adapter_tmp_third_person_v1
models/hf_cache
```

Note: some earlier closed-loop/inference setup cells in the notebooks use `.hf_cache`. The LoRA fine-tuning cells in `openvla_old_versions/OpenVLA14_multiview.ipynb`, especially Cell F and Cell K, use `hf_cache`.

Cell F configures:

```text
DATASET_NAME=panda_pickplace_sim
MAX_STEPS=2000
BATCH_SIZE=4
GRAD_ACCUM_STEPS=4
LORA_RANK=16
LEARNING_RATE=5e-4
USE_QUANTIZATION=False
WANDB_MODE=online unless USE_WANDB_OFFLINE=True
```

## 1. Save and Stop the Current Notebook

In VS Code:

1. Save `openvla_old_versions/OpenVLA14_multiview.ipynb`.
2. Stop any currently running cell.
3. Do not restart the long fine-tuning cell until the notebook is connected to the tmux-launched Jupyter server.

## 2. Start tmux on the Remote Machine

Make sure the lower-left of VS Code shows:

```text
SSH: 100.109.153.126
```

Open `Terminal -> New Terminal`, then run:

```bash
cd /home/fariborz/projects/force-vla
tmux new -s fariborz-openvla-jupyter
```

If the session already exists after a reconnect:

```bash
tmux attach -t fariborz-openvla-jupyter
```

## 3. Activate the OpenVLA Environment

Inside tmux:

```bash
conda activate openvla
```

If conda is not initialized in that terminal, use the direct environment path:

```bash
source /home/fariborz/miniforge3/bin/activate openvla
```

Confirm that the kernel is the expected one:

```bash
which python
python -c "import sys; print(sys.executable)"
python -m jupyter --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

Expected Python:

```text
/home/fariborz/miniforge3/envs/openvla/bin/python
```

## 4. Export the OpenVLA Runtime Variables

Set these before starting Jupyter so the server and every kernel it launches inherit the same paths:

```bash
cd /home/fariborz/projects/force-vla
export HF_HOME=/home/fariborz/projects/force-vla/models/hf_cache
export HF_HUB_CACHE=/home/fariborz/projects/force-vla/models/hf_cache/hub
unset TRANSFORMERS_CACHE
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/home/fariborz/projects/force-vla/external/openvla:${PYTHONPATH}
export WANDB_MODE=online
```

If the lab machine cannot reach W&B or you want local logs only:

```bash
export WANDB_MODE=offline
```

If Hugging Face asks for access to `openvla/openvla-7b`, prefer logging in once in this environment:

```bash
huggingface-cli login
```

Only use notebook token variables as a fallback.

## 5. Start Jupyter Inside tmux

Run:

```bash
python -m jupyter lab --no-browser --ip=127.0.0.1 --port=8888
```

If JupyterLab is unavailable:

```bash
python -m jupyter notebook --no-browser --ip=127.0.0.1 --port=8888
```

Copy the full URL printed by Jupyter, including the token. It will look like:

```text
http://127.0.0.1:8888/lab?token=abc123...
```

Leave this running. Do not press `Ctrl+C`.

## 6. Detach from tmux

Press:

1. `Ctrl+B`
2. release both keys
3. `D`

You should see:

```text
[detached from fariborz-openvla-jupyter]
```

The Jupyter server and any kernels launched from it now continue running on the remote machine.

## 7. Forward Port 8888 in VS Code

While still connected through Remote-SSH:

1. Open the bottom panel.
2. Select the `Ports` tab.
3. Click `Forward a Port`.
4. Enter `8888`.

If local port `8888` is occupied, VS Code may assign another local port. Keep the token from the tmux Jupyter URL, but replace the local port when connecting.

## 8. Connect the Notebook to the tmux Jupyter Server

Open `openvla_old_versions/OpenVLA14_multiview.ipynb`.

1. Click the kernel name in the upper-right.
2. Select `Select Another Kernel`.
3. Select `Existing Jupyter Server`.
4. Select `Enter the URL of the running Jupyter server`.
5. Paste the full URL with the token.

If VS Code forwarded the same port:

```text
http://127.0.0.1:8888/?token=abc123...
```

If VS Code assigned a different local port:

```text
http://127.0.0.1:FORWARDED_PORT/?token=abc123...
```

Then select the `openvla` kernel from that server.

## 9. Run the OpenVLA Cells

For `openvla_old_versions/OpenVLA14_multiview.ipynb`, the important sequence is:

```text
Cell F: server paths and OpenVLA LoRA helpers
third-person RLDS/OXE registration cells
Cell J: TFDS and OpenVLA dataloader verification
Cell K: LoRA fine-tuning
```

Before Cell K, confirm:

```text
RUN_LORA_TRAINING=True
DATASET_VERIFICATION_OK=True
USE_QUANTIZATION=False on the 5090 unless you hit OOM
USE_WANDB_OFFLINE=False for online W&B, True for local-only logging
```

Cell K writes merged/full run outputs under:

```bash
/home/fariborz/projects/force-vla/models/openvla_lora_runs
```

and temporary adapter artifacts under:

```bash
/home/fariborz/projects/force-vla/models/openvla_lora_adapter_tmp_third_person_v1
```

Do not restart or shut down the kernel while Cell K is running.

## During Fine-Tuning

You can disconnect VS Code after the fine-tuning cell starts. The Jupyter server and kernel should remain alive inside tmux.

Useful checks after reconnecting:

```bash
tmux ls
tmux attach -t fariborz-openvla-jupyter
```

Inside the attached tmux session, Jupyter mainly shows server messages. Training progress is in the notebook output, W&B if enabled, and the run directories under `openvla_lora_runs`.

Check GPU use from a separate remote terminal:

```bash
nvidia-smi
```

Check output growth:

```bash
du -sh /home/fariborz/projects/force-vla/models/openvla_lora_runs
du -sh /home/fariborz/projects/force-vla/models/openvla_lora_adapter_tmp_third_person_v1
```

Avoid these while training:

```text
Restart Kernel
Shut Down Kernel
Ctrl+C in the tmux Jupyter terminal
Closing the tmux session with exit
```

## Reconnecting After a Disconnect

1. Remote-SSH back into `100.109.153.126`.
2. Re-forward port `8888` in the VS Code `Ports` tab if needed.
3. Reopen `openvla_old_versions/OpenVLA14_multiview.ipynb`.
4. Connect to the same existing Jupyter server URL, preserving the token.
5. Select the same `openvla` kernel.

If you lost the URL, attach to tmux and inspect the Jupyter output:

```bash
tmux attach -t fariborz-openvla-jupyter
```

You can also ask Jupyter for running servers inside the `openvla` environment:

```bash
conda activate openvla
jupyter server list
```

## Finishing Cleanly

When training is fully finished and outputs are saved:

```bash
tmux attach -t fariborz-openvla-jupyter
```

Then stop Jupyter with `Ctrl+C`, confirm shutdown if prompted, and exit tmux:

```bash
exit
```

## More Reliable Multi-Hour Option

For the longest runs, the most recoverable setup is still to move Cell K's `torchrun` command into a standalone shell script and run that script directly in tmux. The notebook is convenient for Cell F/J setup, visual checks, and analysis; a script gives cleaner logs and easier resume/retry behavior for fine-tuning.

Useful references:

- Jupyter server token security: https://jupyter-server.readthedocs.io/en/stable/operators/security.html
- VS Code Remote-SSH port forwarding: https://code.visualstudio.com/docs/remote/ssh#_forwarding-a-port-creating-ssh-tunnel
- VS Code existing Jupyter server flow: https://code.visualstudio.com/docs/datascience/jupyter-notebooks#_connect-to-a-remote-jupyter-server
