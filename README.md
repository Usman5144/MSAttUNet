# MS-AttUNet

**MS-AttUNet: A Multi-Scale Attention-Guided U-Net for Robust Ultrasound Image Segmentation**

This repository contains the authors’ TensorFlow/Keras model definitions and archived training/evaluation scripts for MS-AttUNet, including its sample-adaptive residual multi-scale fusion module.

> **Release verification status:** The model code and frozen split manifests are bundled. The original frozen data-loading modules must be restored by the author before publication using `scripts/prepare_from_mac.sh`. Training or evaluation has **not** been validated end-to-end in this prepared archive. This is not yet a fully self-contained reproduction package.

## Highlights

- Four-stage U-Net-family encoder/decoder and attention-gated skip connections
- Bottleneck multi-scale branches: 1×1, dilated 3×3 at dilation 1/2/4, and global average pooling
- Sample-adaptive softmax weights using a 512 → 64 → 5 gating network
- Weighted fusion plus learned fusion projection and residual bottleneck projection
- Dataset-specific experiments on BUSI, DDTI and TN3K with frozen train/validation/test manifests

## Repository layout

| Path | Purpose |
| --- | --- |
| `msattunet_code/models/adaptive_msattunet.py` | Proposed adaptive model and fusion module |
| `msattunet_code/models/` | TensorFlow U-Net-family reference implementations |
| `msattunet_code/data/` | Original frozen data loaders (added by author using setup script) |
| `msattunet_code/configs/revision_*.yaml` | Final dataset configurations |
| `splits_portable/*.json` | Frozen data split manifests (sample IDs/paths only, no images) |
| `msattunet_code/train_revision.py` | Frozen revision training pipeline |
| `msattunet_code/evaluate_revision.py` | Frozen evaluation and per-image metrics |
| `msattunet_code/export_predictions_keras.py` | Export model predictions |
| `msattunet_code/aggregate_statistics.py` | Summarize multi-seed statistics |
| `msattunet_code/derive_complexity.py` | Code-derived Conv/Dense-only complexity estimates |

## Preparing a local checkout (author)

The frozen data loaders were omitted from the earlier curated archive. On the machine containing the original source, run:

```bash
bash scripts/prepare_from_mac.sh
```

This copies *only four original Python loader modules*, then checks all Python source syntax and the three split manifest sizes. It never copies raw ultrasound images. If your source directory differs, pass its `code/src` path as the first argument.

## Dependencies

See `requirements.txt` for packages imported by the archived TensorFlow portion. Versions remain unpinned until verified against the frozen training environment. PyTorch baseline adapters and their external pretrained weights are **not included** in this code package.

## Data and split placement

Images, masks, and model weights are **not included**. The preserved manifest paths resolve relative to the project root. For example, BUSI paths follow `data/Dataset_BUSI_with_GT/...` and `data/BUSI_union_masks/...`. DDTI and TN3K use their corresponding `data/...` layout. Download and use the datasets in accordance with their owners’ licenses.

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| BUSI | 546 | 156 | 78 |
| DDTI | 344 | 87 | 47 |
| TN3K | 2303 | 576 | 614 (official) |

## Example commands (after restoring data loaders and installing compatible dependencies)

```bash
python3 -m msattunet_code.train_revision \
  --config msattunet_code/configs/revision_busi.yaml \
  --model adaptive_msattunet --seed 42 \
  --project_root . --smoke

python3 -m msattunet_code.evaluate_revision \
  --config msattunet_code/configs/revision_busi.yaml \
  --model_path smoke_results/busi/adaptive_msattunet/seed_42/best.keras \
  --project_root . --out_dir smoke_eval/busi/adaptive_msattunet/seed_42
```

The `--smoke` run is only a small pipeline check and **does not reproduce published metrics**. The final experiments used seeds 42, 43, 44 and full 100-epoch maximum training with early stopping.

## Model complexity

`python3 -m msattunet_code.derive_complexity` writes `complexity_estimates.csv`. Reported GFLOPs are approximate **Conv2D-and-Dense-only**, count two FLOPs per MAC and exclude elementwise, normalization, and other operations. They are not measured inference latencies.

## Code availability and provenance

The repository is being prepared as a public research implementation. The initial release does not bundle data, checkpoints, results, or third-party pretrained baselines. A public URL can be added to the paper once GitHub publication and checkout tests are verified.

## Citation

Ahmed, U., Adnan, M., and Haseeb, L. *MS-AttUNet: A Multi-Scale Attention-Guided U-Net for Robust Ultrasound Image Segmentation*. Manuscript under review.

## License

A license has not yet been selected. The authors should confirm the applicable institutional and third-party licensing requirements before adding a license file.

## R3 revision

The updated evaluated implementation, corrected split
manifests, per-image experimental results, and statistical
analysis are available in the [R3 reproducibility package](R3/README.md).

Use R3 for reproducing the revised manuscript results.
The earlier implementation is retained for historical reference.
