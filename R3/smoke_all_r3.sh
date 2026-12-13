#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/root/MSAttUNet_R3"
cd "$ROOT"

TF="$ROOT/.venv_tf_linux/bin/python"
PT="$ROOT/.venv_pt_linux/bin/python"

export CUDA_VISIBLE_DEVICES=0
export TF_FORCE_GPU_ALLOW_GROWTH=true
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p r3_smoke

echo "========== PREPARE SMOKE CONFIG =========="

"$TF" - <<'PY'
import json
import yaml
from pathlib import Path

root = Path.cwd()

cfg = yaml.safe_load(
    (root / "code/configs/revision_busi.yaml").read_text()
)

manifest = json.loads(
    (root / cfg["data"]["manifest"]).read_text()
)

for split, n in [("train", 8), ("val", 4), ("test", 4)]:
    manifest[split] = manifest[split][:n]

(root / "r3_smoke/manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

cfg["data"]["manifest"] = "r3_smoke/manifest.json"
cfg["training"]["epochs"] = 1
cfg["training"]["batch_size"] = 2

(root / "r3_smoke/config.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False)
)

print("PASS: Separate smoke configuration")
PY

CFG="$ROOT/r3_smoke/config.yaml"

echo "========== TENSORFLOW MODELS =========="

cd "$ROOT/code"

for MODEL in unet resunet attunet unetpp \
             ms_attunet adaptive_msattunet
do
    echo "========== SMOKE: $MODEL =========="

    PYTHONPATH=. "$TF" -u -m src.train_revision \
        --config "$CFG" \
        --model "$MODEL" \
        --seed 42 \
        --project_root "$ROOT" \
        --smoke

    test -s "$ROOT/smoke_results/busi/$MODEL/seed_42/best.keras"

    echo "PASS: $MODEL"
done

echo "========== TRANSUNET =========="

cd "$ROOT/external_baselines/TransUNet"

PYTHONPATH=. "$PT" -u \
    revision_adapter/train_transunet_revision.py \
    --config "$CFG" \
    --project_root "$ROOT" \
    --seed 42 \
    --output_dir "$ROOT/r3_smoke/transunet" \
    --pretrained_npz pretrained/R50+ViT-B_16.npz

test -s "$ROOT/r3_smoke/transunet/best.pt"
echo "PASS: TransUNet"

echo "========== SWIN-UNET =========="

cd "$ROOT/external_baselines/Swin-Unet"

PYTHONPATH=. "$PT" -u \
    revision_adapter/train_swinunet_revision.py \
    --config "$CFG" \
    --project_root "$ROOT" \
    --seed 42 \
    --output_dir "$ROOT/r3_smoke/swinunet" \
    --pretrained_pth pretrained_ckpt/swin_tiny_patch4_window7_224.pth

test -s "$ROOT/r3_smoke/swinunet/best.pt"
echo "PASS: Swin-Unet"

echo "========== LGFFM =========="

cd "$ROOT/external_baselines/LGFFM"

PYTHONPATH=. "$PT" -u \
    revision_adapter/train_lgffm_revision.py \
    --config "$CFG" \
    --project_root "$ROOT" \
    --seed 42 \
    --output_dir "$ROOT/r3_smoke/lgffm" \
    --sam2_checkpoint checkpoints/sam2_hiera_large.pt

test -s "$ROOT/r3_smoke/lgffm/best.pt"
echo "PASS: LGFFM"

echo "=========================================="
echo "PASS: ALL NINE MODEL SMOKE TESTS"
echo "=========================================="

