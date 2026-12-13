#!/usr/bin/env bash

set -Eeuo pipefail

# ============================================================
# MS-AttUNet MAJOR REVISION
# Final A800 experiment launcher
#
# 3 datasets × 9 models × 3 seeds = 81 training runs
#
# Completed stages are skipped.
# Interrupted training stages are restarted cleanly.
# ============================================================

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GPU_ID="${GPU_ID:-0}"

# Set these two paths on the Linux/A800 machine.
TF_PYTHON="${TF_PYTHON:-$ROOT/.venv_tf_linux/bin/python}"
PT_PYTHON="${PT_PYTHON:-$ROOT/.venv_pt_linux/bin/python}"

FREEZE="$ROOT/r3_protocol"

RESULTS="$ROOT/results"
PREDICTIONS="$ROOT/predictions"
SCORES="$ROOT/scores"
LOGS="$ROOT/logs"
STATUS="$ROOT/final_status"

TRANSUNET_ROOT="$ROOT/external_baselines/TransUNet"
SWINUNET_ROOT="$ROOT/external_baselines/Swin-Unet"
LGFFM_ROOT="$ROOT/external_baselines/LGFFM"

TRANSUNET_PRETRAINED="$TRANSUNET_ROOT/pretrained/R50+ViT-B_16.npz"
SWINUNET_PRETRAINED="$SWINUNET_ROOT/pretrained_ckpt/swin_tiny_patch4_window7_224.pth"
LGFFM_PRETRAINED="$LGFFM_ROOT/checkpoints/sam2_hiera_large.pt"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TF_FORCE_GPU_ALLOW_GROWTH=true
SHARD_COUNT="${R3_SHARD_COUNT:-1}"
SHARD_INDEX="${R3_SHARD_INDEX:-0}"
[[ "$SHARD_COUNT" =~ ^[1-9][0-9]*$ && "$SHARD_INDEX" =~ ^[0-9]+$ ]] && (( SHARD_INDEX < SHARD_COUNT )) || { echo "Invalid shard configuration"; exit 2; }


# ============================================================
# Experiment matrix
# ============================================================

DATASETS=(
    "busi"
    "ddti"
    "tn3k"
)

SEEDS=(
    42
    43
    44
)

TF_MODELS=(
    "unet"
    "resunet"
    "attunet"
    "unetpp"
    "adaptive_msattunet"
    "ms_attunet"
)

PT_MODELS=(
    "transunet"
    "swinunet"
    "lgffm"
)


config_for_dataset() {
    case "$1" in
        busi)
            echo "$ROOT/code/configs/revision_busi.yaml"
            ;;
        ddti)
            echo "$ROOT/code/configs/revision_ddti.yaml"
            ;;
        tn3k)
            echo "$ROOT/code/configs/revision_tn3k.yaml"
            ;;
        *)
            echo "Unknown dataset: $1" >&2
            exit 1
            ;;
    esac
}


# ============================================================
# Helpers
# ============================================================

timestamp() {
    date "+%Y-%m-%d %H:%M:%S"
}


run_logged() {
    local logfile="$1"
    shift

    mkdir -p "$(dirname "$logfile")"

    echo "============================================================" | tee -a "$logfile"
    echo "START: $(timestamp)" | tee -a "$logfile"
    echo "COMMAND: $*" | tee -a "$logfile"
    echo "============================================================" | tee -a "$logfile"

    set +e

    "$@" 2>&1 | tee -a "$logfile"

    local rc=${PIPESTATUS[0]}

    set -e

    echo "============================================================" | tee -a "$logfile"
    echo "END: $(timestamp)" | tee -a "$logfile"
    echo "RETURN CODE: $rc" | tee -a "$logfile"
    echo "============================================================" | tee -a "$logfile"

    return "$rc"
}


require_file() {
    if [[ ! -f "$1" ]]; then
        echo "ERROR: required file missing:"
        echo "$1"
        exit 1
    fi
}


require_python() {
    if [[ ! -x "$1" ]]; then
        echo "ERROR: Python executable not found:"
        echo "$1"
        exit 1
    fi
}


verify_sha256_file() {
    local manifest="$1"

    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c "$manifest"
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 -c "$manifest"
    else
        echo "ERROR: neither sha256sum nor shasum exists."
        exit 1
    fi
}


# ============================================================
# PRE-FLIGHT
# ============================================================

echo
echo "============================================================"
echo "FINAL EXPERIMENT PRE-FLIGHT"
echo "============================================================"
echo "Project: $ROOT"
echo "GPU: $GPU_ID"
echo "TensorFlow Python: $TF_PYTHON"
echo "PyTorch Python: $PT_PYTHON"
echo


require_python "$TF_PYTHON"
require_python "$PT_PYTHON"

require_file "$FREEZE/SHA256SUMS.txt"
require_file "$FREEZE/PRETRAINED_SHA256.txt"

require_file "$TRANSUNET_PRETRAINED"
require_file "$SWINUNET_PRETRAINED"
require_file "$LGFFM_PRETRAINED"


echo "[1/6] Frozen protocol checksums"

cd "$ROOT"

verify_sha256_file \
    "$FREEZE/SHA256SUMS.txt"


echo
echo "[2/6] Pretrained checkpoint checksums"

verify_sha256_file \
    "$FREEZE/PRETRAINED_SHA256.txt"


echo
echo "[3/6] GPU visibility"

"$PT_PYTHON" - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit(
        "ERROR: PyTorch cannot see CUDA."
    )

print("CUDA device count:", torch.cuda.device_count())
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
PY


echo
echo "[4/6] TensorFlow GPU visibility"

"$TF_PYTHON" - <<'PY'
import tensorflow as tf

print("TensorFlow:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

print("TensorFlow GPUs:", gpus)

if not gpus:
    raise SystemExit(
        "ERROR: TensorFlow cannot see a GPU."
    )
PY


echo
echo "[5/6] Dataset/manifest integrity"

ROOT_FOR_CHECK="$ROOT" "$TF_PYTHON" - <<'PY'
import json
import os
from pathlib import Path

import yaml

root = Path(
    os.environ["ROOT_FOR_CHECK"]
).resolve()

configs = [
    root / "code/configs/revision_busi.yaml",
    root / "code/configs/revision_ddti.yaml",
    root / "code/configs/revision_tn3k.yaml",
]

total_files = 0

for cfg_path in configs:
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    manifest_path = (
        root / cfg["data"]["manifest"]
    ).resolve()

    if not manifest_path.exists():
        raise FileNotFoundError(
            manifest_path
        )

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    print()
    print(
        cfg["dataset_name"],
        "manifest:",
        manifest_path,
    )

    for split in ("train", "val", "test"):
        records = manifest[split]

        print(
            " ",
            split,
            len(records),
        )

        for rec in records:
            for key in ("image", "mask"):
                p = Path(
                    str(rec[key])
                ).expanduser()

                if not p.is_absolute():
                    p = root / p

                if not p.exists():
                    raise FileNotFoundError(
                        f"{cfg['dataset_name']} "
                        f"{split} "
                        f"{key}: {p}"
                    )

                total_files += 1

print()
print(
    "DATASET PREFLIGHT PASSED."
)

print(
    "Resolved image/mask references:",
    total_files,
)
PY


echo
echo "[6/6] Verify data hashes and output directories"
"$TF_PYTHON" "$ROOT/verify_r3_data.py"

mkdir -p \
    "$RESULTS" \
    "$PREDICTIONS" \
    "$SCORES" \
    "$LOGS" \
    "$STATUS"

echo
echo "PRE-FLIGHT PASSED."
echo "============================================================"
echo

if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
    echo "PREFLIGHT_ONLY=1: stopping before experiment matrix."
    exit 0
fi


# ============================================================
# Common scoring
# ============================================================

score_predictions() {
    local dataset="$1"
    local model="$2"
    local seed="$3"
    local config="$4"
    local prediction_file="$5"
    local score_dir="$6"
    local status_dir="$7"
    local log_dir="$8"

    if [[ -f "$status_dir/SCORE_DONE" ]] &&
       [[ -f "$score_dir/per_image_metrics.csv" ]]; then

        echo "[SKIP] scoring already complete"
        return
    fi

    rm -rf "$score_dir"
    mkdir -p "$score_dir"

    cd "$ROOT/code"

    run_logged \
        "$log_dir/score.log" \
        env PYTHONPATH=. \
        "$TF_PYTHON" \
        -u \
        -m src.score_predictions \
        --config "$config" \
        --predictions "$prediction_file" \
        --project_root "$ROOT" \
        --out_dir "$score_dir"

    require_file \
        "$score_dir/per_image_metrics.csv"

    touch "$status_dir/SCORE_DONE"
}


# ============================================================
# TensorFlow models
# ============================================================

run_tf_model() {
    local dataset="$1"
    local model="$2"
    local seed="$3"
    local config="$4"

    local train_dir="$RESULTS/$dataset/$model/seed_$seed"

    local prediction_dir="$PREDICTIONS/$dataset/$model/seed_$seed"
    local prediction_file="$prediction_dir/predictions.npz"

    local score_dir="$SCORES/$dataset/$model/seed_$seed"

    local status_dir="$STATUS/$dataset/$model/seed_$seed"
    local log_dir="$LOGS/$dataset/$model/seed_$seed"

    local checkpoint="$train_dir/best.keras"

    mkdir -p \
        "$prediction_dir" \
        "$status_dir" \
        "$log_dir"


    echo
    echo "============================================================"
    echo "RUN"
    echo "Dataset: $dataset"
    echo "Model:   $model"
    echo "Seed:    $seed"
    echo "Backend: TensorFlow"
    echo "============================================================"


    # ---------------- TRAIN ----------------

    if [[ -f "$status_dir/TRAIN_DONE" ]] &&
       [[ -f "$checkpoint" ]]; then

        echo "[SKIP] training already complete"

    else

        echo "[RUN] training"

        rm -rf "$train_dir"
        rm -f "$status_dir/TRAIN_DONE"

        cd "$ROOT/code"

        run_logged \
            "$log_dir/train.log" \
            env PYTHONPATH=. \
            "$TF_PYTHON" \
            -u \
            -m src.train_revision \
            --config "$config" \
            --model "$model" \
            --seed "$seed" \
            --project_root "$ROOT"

        require_file "$checkpoint"

        touch "$status_dir/TRAIN_DONE"
    fi


    # ---------------- EXPORT ----------------

    if [[ -f "$status_dir/EXPORT_DONE" ]] &&
       [[ -f "$prediction_file" ]]; then

        echo "[SKIP] prediction export already complete"

    else

        echo "[RUN] prediction export"

        rm -f "$prediction_file"
        rm -f "$status_dir/EXPORT_DONE"

        cd "$ROOT/code"

        run_logged \
            "$log_dir/export.log" \
            env PYTHONPATH=. \
            "$TF_PYTHON" \
            -u \
            -m src.export_predictions_keras \
            --config "$config" \
            --model_path "$checkpoint" \
            --project_root "$ROOT" \
            --output "$prediction_file"

        require_file "$prediction_file"

        touch "$status_dir/EXPORT_DONE"
    fi


    # ---------------- SCORE ----------------

    score_predictions \
        "$dataset" \
        "$model" \
        "$seed" \
        "$config" \
        "$prediction_file" \
        "$score_dir" \
        "$status_dir" \
        "$log_dir"

    touch "$status_dir/RUN_DONE"

    echo "[DONE] $dataset / $model / seed $seed"
}


# ============================================================
# TransUNet
# ============================================================

run_transunet() {
    local dataset="$1"
    local seed="$2"
    local config="$3"

    local model="transunet"

    local train_dir="$RESULTS/$dataset/$model/seed_$seed"

    local prediction_dir="$PREDICTIONS/$dataset/$model/seed_$seed"
    local prediction_file="$prediction_dir/predictions.npz"

    local score_dir="$SCORES/$dataset/$model/seed_$seed"

    local status_dir="$STATUS/$dataset/$model/seed_$seed"
    local log_dir="$LOGS/$dataset/$model/seed_$seed"

    local checkpoint="$train_dir/best.pt"

    mkdir -p \
        "$prediction_dir" \
        "$status_dir" \
        "$log_dir"


    echo
    echo "============================================================"
    echo "RUN"
    echo "Dataset: $dataset"
    echo "Model:   TransUNet"
    echo "Seed:    $seed"
    echo "============================================================"


    if [[ -f "$status_dir/TRAIN_DONE" ]] &&
       [[ -f "$checkpoint" ]]; then

        echo "[SKIP] training already complete"

    else

        rm -rf "$train_dir"
        rm -f "$status_dir/TRAIN_DONE"

        cd "$TRANSUNET_ROOT"

        run_logged \
            "$log_dir/train.log" \
            env PYTHONPATH=. \
            "$PT_PYTHON" \
            -u \
            revision_adapter/train_transunet_revision.py \
            --config "$config" \
            --project_root "$ROOT" \
            --seed "$seed" \
            --output_dir "$train_dir" \
            --pretrained_npz "$TRANSUNET_PRETRAINED"

        require_file "$checkpoint"

        touch "$status_dir/TRAIN_DONE"
    fi


    if [[ -f "$status_dir/EXPORT_DONE" ]] &&
       [[ -f "$prediction_file" ]]; then

        echo "[SKIP] export already complete"

    else

        rm -f "$prediction_file"
        rm -f "$status_dir/EXPORT_DONE"

        cd "$TRANSUNET_ROOT"

        run_logged \
            "$log_dir/export.log" \
            env PYTHONPATH=. \
            "$PT_PYTHON" \
            -u \
            revision_adapter/export_transunet_predictions.py \
            --config "$config" \
            --project_root "$ROOT" \
            --checkpoint "$checkpoint" \
            --output "$prediction_file" \
            --batch_size 8

        require_file "$prediction_file"

        touch "$status_dir/EXPORT_DONE"
    fi


    score_predictions \
        "$dataset" \
        "$model" \
        "$seed" \
        "$config" \
        "$prediction_file" \
        "$score_dir" \
        "$status_dir" \
        "$log_dir"

    touch "$status_dir/RUN_DONE"

    echo "[DONE] $dataset / TransUNet / seed $seed"
}


# ============================================================
# Swin-Unet
# ============================================================

run_swinunet() {
    local dataset="$1"
    local seed="$2"
    local config="$3"

    local model="swinunet"

    local train_dir="$RESULTS/$dataset/$model/seed_$seed"

    local prediction_dir="$PREDICTIONS/$dataset/$model/seed_$seed"
    local prediction_file="$prediction_dir/predictions.npz"

    local score_dir="$SCORES/$dataset/$model/seed_$seed"

    local status_dir="$STATUS/$dataset/$model/seed_$seed"
    local log_dir="$LOGS/$dataset/$model/seed_$seed"

    local checkpoint="$train_dir/best.pt"

    mkdir -p \
        "$prediction_dir" \
        "$status_dir" \
        "$log_dir"


    echo
    echo "============================================================"
    echo "RUN"
    echo "Dataset: $dataset"
    echo "Model:   Swin-Unet"
    echo "Seed:    $seed"
    echo "============================================================"


    if [[ -f "$status_dir/TRAIN_DONE" ]] &&
       [[ -f "$checkpoint" ]]; then

        echo "[SKIP] training already complete"

    else

        rm -rf "$train_dir"
        rm -f "$status_dir/TRAIN_DONE"

        cd "$SWINUNET_ROOT"

        run_logged \
            "$log_dir/train.log" \
            env PYTHONPATH=. \
            "$PT_PYTHON" \
            -u \
            revision_adapter/train_swinunet_revision.py \
            --config "$config" \
            --project_root "$ROOT" \
            --seed "$seed" \
            --output_dir "$train_dir" \
            --pretrained_pth "$SWINUNET_PRETRAINED"

        require_file "$checkpoint"

        touch "$status_dir/TRAIN_DONE"
    fi


    if [[ -f "$status_dir/EXPORT_DONE" ]] &&
       [[ -f "$prediction_file" ]]; then

        echo "[SKIP] export already complete"

    else

        rm -f "$prediction_file"
        rm -f "$status_dir/EXPORT_DONE"

        cd "$SWINUNET_ROOT"

        run_logged \
            "$log_dir/export.log" \
            env PYTHONPATH=. \
            "$PT_PYTHON" \
            -u \
            revision_adapter/export_swinunet_predictions.py \
            --config "$config" \
            --project_root "$ROOT" \
            --checkpoint "$checkpoint" \
            --output "$prediction_file" \
            --batch_size 8

        require_file "$prediction_file"

        touch "$status_dir/EXPORT_DONE"
    fi


    score_predictions \
        "$dataset" \
        "$model" \
        "$seed" \
        "$config" \
        "$prediction_file" \
        "$score_dir" \
        "$status_dir" \
        "$log_dir"

    touch "$status_dir/RUN_DONE"

    echo "[DONE] $dataset / Swin-Unet / seed $seed"
}


# ============================================================
# LGFFM
# ============================================================

run_lgffm() {
    local dataset="$1"
    local seed="$2"
    local config="$3"

    local model="lgffm"

    local train_dir="$RESULTS/$dataset/$model/seed_$seed"

    local prediction_dir="$PREDICTIONS/$dataset/$model/seed_$seed"
    local prediction_file="$prediction_dir/predictions.npz"

    local score_dir="$SCORES/$dataset/$model/seed_$seed"

    local status_dir="$STATUS/$dataset/$model/seed_$seed"
    local log_dir="$LOGS/$dataset/$model/seed_$seed"

    local checkpoint="$train_dir/best.pt"

    mkdir -p \
        "$prediction_dir" \
        "$status_dir" \
        "$log_dir"


    echo
    echo "============================================================"
    echo "RUN"
    echo "Dataset: $dataset"
    echo "Model:   LGFFM"
    echo "Seed:    $seed"
    echo "============================================================"


    if [[ -f "$status_dir/TRAIN_DONE" ]] &&
       [[ -f "$checkpoint" ]]; then

        echo "[SKIP] training already complete"

    else

        rm -rf "$train_dir"
        rm -f "$status_dir/TRAIN_DONE"

        cd "$LGFFM_ROOT"

        run_logged \
            "$log_dir/train.log" \
            env PYTHONPATH=. \
            "$PT_PYTHON" \
            -u \
            revision_adapter/train_lgffm_revision.py \
            --config "$config" \
            --project_root "$ROOT" \
            --seed "$seed" \
            --output_dir "$train_dir" \
            --sam2_checkpoint "$LGFFM_PRETRAINED"

        require_file "$checkpoint"

        touch "$status_dir/TRAIN_DONE"
    fi


    if [[ -f "$status_dir/EXPORT_DONE" ]] &&
       [[ -f "$prediction_file" ]]; then

        echo "[SKIP] export already complete"

    else

        rm -f "$prediction_file"
        rm -f "$status_dir/EXPORT_DONE"

        cd "$LGFFM_ROOT"

        run_logged \
            "$log_dir/export.log" \
            env PYTHONPATH=. \
            "$PT_PYTHON" \
            -u \
            revision_adapter/export_lgffm_predictions.py \
            --config "$config" \
            --project_root "$ROOT" \
            --checkpoint "$checkpoint" \
            --sam2_checkpoint "$LGFFM_PRETRAINED" \
            --output "$prediction_file" \
            --batch_size 1

        require_file "$prediction_file"

        touch "$status_dir/EXPORT_DONE"
    fi


    score_predictions \
        "$dataset" \
        "$model" \
        "$seed" \
        "$config" \
        "$prediction_file" \
        "$score_dir" \
        "$status_dir" \
        "$log_dir"

    touch "$status_dir/RUN_DONE"

    echo "[DONE] $dataset / LGFFM / seed $seed"
}


# ============================================================
# MAIN LOOP
# ============================================================

# Shard entire model/seed runs; no two workers share a run directory.
TOTAL_RUNS=$(( ${#DATASETS[@]} * 9 * ${#SEEDS[@]} ))
RUN_INDEX=0
for dataset in "${DATASETS[@]}"; do
    config="$(config_for_dataset "$dataset")"
    require_file "$config"
    for seed in "${SEEDS[@]}"; do
        for model in "${TF_MODELS[@]}" "${PT_MODELS[@]}"; do
            i="$RUN_INDEX"
            RUN_INDEX=$((RUN_INDEX + 1))
            if (( i % SHARD_COUNT != SHARD_INDEX )); then continue; fi
            echo "GLOBAL RUN: $RUN_INDEX / $TOTAL_RUNS; shard $SHARD_INDEX/$SHARD_COUNT"
            case "$model" in
                transunet) run_transunet "$dataset" "$seed" "$config" ;;
                swinunet) run_swinunet "$dataset" "$seed" "$config" ;;
                lgffm) run_lgffm "$dataset" "$seed" "$config" ;;
                *) run_tf_model "$dataset" "$model" "$seed" "$config" ;;
            esac
            if [[ "$dataset" == busi && "$model" =~ ^(resunet|attunet|ms_attunet|adaptive_msattunet)$ ]]; then
                cd "$ROOT/code"
                run_logged "$LOGS/$dataset/$model/seed_$seed/robustness.log" env PYTHONPATH="$ROOT/code" "$TF_PYTHON" -u "$ROOT/r3_robustness.py" --root "$ROOT" --model "$model" --seed "$seed"
            fi
        done
    done
done
echo "SHARD COMPLETE $SHARD_INDEX / $SHARD_COUNT"
