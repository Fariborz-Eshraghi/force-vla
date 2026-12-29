$ErrorActionPreference = "Stop"

# Run this from PowerShell after installing TensorFlow/TFDS in the chosen Python environment.
# It converts the two-demo OpenVLA08 smoke dataset into TFDS/RLDS format.

$env:PANDA_PICKPLACE_RAW_DIR = "D:\Origins\Polimi\Thesis\Codes\OpenVLA_LoRA_Data\panda_pickplace_commanded_gripper_contact_20260707_181514"
$env:TFDS_DATA_DIR = "D:\Origins\Polimi\Thesis\Codes\RLDS_TFDS"
$venvDir = "D:\Origins\Polimi\Thesis\Codes\rlds_tfds_venv"

Set-Location "C:\Users\farib\Dropbox\Applications\Institutes\UCL\Facilities\Simulation\MuJoCo\RunLocal\rlds_builders\panda_pickplace_sim"

& "$venvDir\Scripts\tfds.exe" build --overwrite --data_dir "$env:TFDS_DATA_DIR"
