#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export TF_PYTHON="${TF_PYTHON:-$ROOT/.venv_tf_linux/bin/python}"
export PT_PYTHON="${PT_PYTHON:-$ROOT/.venv_pt_linux/bin/python}"
# Use only the explicitly selected GPUs, default to every visible physical GPU.
GPU_LIST="${GPU_LIST:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
IFS=, read -r -a GPUS <<< "$GPU_LIST"
[[ ${#GPUS[@]} -gt 0 ]] || { echo 'No GPU selected'; exit 1; }
# Prevent competing launchers with different shard counts.
mkdir -p r3_launcher_logs
LOCK="$ROOT/r3_launcher_logs/active.lock"
mkdir "$LOCK" || { echo "Another launcher is active (or stale lock $LOCK). Inspect running workers before removing lock."; exit 1; }
trap 'rmdir "$LOCK"' EXIT
# Check framework GPU visibility, frozen source, weights and data before training.
PREFLIGHT_ONLY=1 GPU_ID="${GPUS[0]}" bash run_r3_a800.sh
pids=()
for i in "${!GPUS[@]}"; do
    g="${GPUS[$i]}"
    GPU_ID="$g" R3_SHARD_COUNT="${#GPUS[@]}" R3_SHARD_INDEX="$i" bash run_r3_a800.sh > "r3_launcher_logs/gpu_${g}.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( failed == 0 )) || { echo 'At least one worker failed. Inspect r3_launcher_logs. Completed runs will be retained.'; exit 1; }
"$TF_PYTHON" r3_statistics.py --root "$ROOT"
echo 'ALL R3 TRAINING AND ANALYSIS COMPLETE'
