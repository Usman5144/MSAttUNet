#!/usr/bin/env bash
set -Eeuo pipefail

cd /root/MSAttUNet_R3
ROOT="$PWD"
mkdir -p r3_setup

echo "========== FIX PYTHON VENV =========="

apt-get update -qq
DEBIAN_FRONTEND=noninteractive \
    apt-get install -y python3.10-venv

echo "========== TENSORFLOW SETUP =========="

python3 -m venv --clear .venv_tf_linux

TF="$ROOT/.venv_tf_linux/bin/python"

"$TF" -m pip install --no-cache-dir \
    -r r3_protocol/pip_freeze_tensorflow.txt

"$TF" -m pip check

echo "========== PYTORCH SETUP =========="

python3 -m venv --system-site-packages .venv_pt_linux

PT="$ROOT/.venv_pt_linux/bin/python"

"$PT" - <<'PY'
import torch
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

assert torch.__version__ == "2.3.0a0+40ec155e58.nv24.3"

missing = []

for line in Path(
    "r3_protocol/pip_freeze_pytorch.txt"
).read_text().splitlines():

    line = line.strip()

    if "==" not in line or " @ " in line:
        continue

    name, required = line.split("==", 1)

    try:
        installed = version(name)
    except PackageNotFoundError:
        installed = None

    if installed != required:
        missing.append(line)
        print(name, installed, "->", required)

Path("r3_setup/pt_missing_pins.txt").write_text(
    "\n".join(missing) + "\n"
)

print("Packages requiring installation:", len(missing))
PY

if grep -q '==' r3_setup/pt_missing_pins.txt; then
    "$PT" -m pip install --no-cache-dir --no-deps \
        -r r3_setup/pt_missing_pins.txt
fi

echo "========== VERIFY PYTORCH =========="

"$PT" - <<'PY'
import torch
import torchvision
import numpy
import timm
import einops
import hydra
import pytorch_wavelets

assert torch.cuda.is_available()
assert torch.__version__ == "2.3.0a0+40ec155e58.nv24.3"

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("PASS: PyTorch")
PY

echo "========== VERIFY TENSORFLOW =========="

"$TF" - <<'PY'
import tensorflow as tf

print("TensorFlow:", tf.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)

assert gpus, "TensorFlow GPU unavailable"

print("PASS: TensorFlow")
PY

"$TF" -m pip freeze > r3_setup/actual_tf_freeze.txt
"$PT" -m pip freeze > r3_setup/actual_pt_freeze.txt

echo "========== FINAL PREFLIGHT =========="

PREFLIGHT_ONLY=1 GPU_ID=0 bash run_r3_a800.sh

echo "=========================================="
echo "PASS: ENVIRONMENTS AND PREFLIGHT"
echo "=========================================="
