$ErrorActionPreference = "Stop"

# Separate RLDS/TFDS conversion environment. This avoids changing the OpenVLA/MuJoCo notebook environment.
$venvDir = "D:\Origins\Polimi\Thesis\Codes\rlds_tfds_venv"

python -m venv "$venvDir"
& "$venvDir\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel

# TensorFlow 2.10.1 is the safest native-Windows choice for Python 3.10.
# Apache Beam is intentionally omitted for the smoke conversion; add it later only if we parallelize.
& "$venvDir\Scripts\python.exe" -m pip install `
  "tensorflow==2.10.1" `
  "tensorflow-datasets==4.8.3" `
  "numpy>=1.23.0,<1.24" `
  "pillow>=10.0.0,<13" `
  "protobuf>=3.19.6,<3.20"

Write-Host ""
Write-Host "RLDS env ready:"
Write-Host "$venvDir\Scripts\python.exe"
