param(
  [string]$RawDir = "D:\Origins\Polimi\Thesis\Codes\OpenVLA_LoRA_Data\panda_pickplace_commanded_gripper_contact_20260707_181514",
  [string]$TfdsDataDir = "D:\Origins\Polimi\Thesis\Codes\RLDS_TFDS",
  [string]$VenvDir = "D:\Origins\Polimi\Thesis\Codes\rlds_tfds_venv"
)

$ErrorActionPreference = "Stop"

$env:PANDA_PICKPLACE_RAW_DIR = $RawDir
$env:TFDS_DATA_DIR = $TfdsDataDir

Set-Location "C:\Users\farib\Dropbox\Applications\Institutes\UCL\Facilities\Simulation\MuJoCo\RunLocal\rlds_builders\panda_pickplace_sim"

Write-Host "Raw data: $env:PANDA_PICKPLACE_RAW_DIR"
Write-Host "TFDS output: $env:TFDS_DATA_DIR"

& "$VenvDir\Scripts\tfds.exe" build --overwrite --data_dir "$env:TFDS_DATA_DIR"
