# MS-AttUNet: R3 Reproducibility Package

This directory contains the evaluated implementation and
experimental evidence associated with the revised manuscript.

## Experimental protocol

- Datasets: BUSI, DDTI and TN3K.
- Nine models or architectural variants.
- Training seeds: 42, 43 and 44.
- 81 independent training and clean-test evaluation runs.
- 36 additional degraded-image evaluations on BUSI.
- Common evaluation resolution: 256 x 256.
- Prediction threshold: 0.5.

## Corrected dataset partitions

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| BUSI | 463 | 149 | 78 |
| DDTI | 186 | 72 | 47 |
| TN3K | 2135 | 567 | 614 |

The original test partitions remain unchanged.
DDTI evaluation accounts for repeated images from the same case.

## Repository structure

| Directory | Contents |
|---|---|
| code/ | Evaluated segmentation implementation and configurations |
| external_baselines/ | Baseline adapters and available upstream code |
| splits_portable/ | Frozen corrected split manifests |
| r3_audit/ | Duplicate screening and quarantine records |
| r3_protocol/ | Environment specifications and frozen checksums |
| scores/ | All 81 clean per-image evaluations |
| robustness/ | All 36 degraded-image per-image evaluations |
| results/ | Training histories and run metadata |
| final_status/ | Completed experiment records |
| r3_final_statistics/ | Eight statistical output files |

## Reproduce statistical analysis

The statistical analysis requires no GPU, dataset images,
prediction arrays or trained checkpoints.

Use Python 3.10 and the following dependencies:

    python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3

From the R3 directory:

    python r3_statistics.py --root . --bootstrap 10000 --bootstrap_seed 2026

This regenerates the eight statistical files in
r3_final_statistics/. Use a separate working copy to
preserve the originally published output files.

## Reproduce model training

The original experiments used an NVIDIA A800 GPU.

The evaluated TensorFlow and PyTorch environments are
documented in r3_protocol/.

Obtain BUSI, DDTI and TN3K from their original sources.
Arrange the image and mask files according to the relative
paths in splits_portable/ and r3_audit/retained_inventory.csv.

The pretrained baseline checkpoints must be obtained
separately. Their expected paths and checksums are provided
in r3_protocol/PRETRAINED_SHA256.txt.

Obtain the Swin-Unet upstream source separately as described
in external_baselines/Swin-Unet/UPSTREAM.md.

Use a fresh working copy without existing final_status/,
results/, scores/ or robustness/ output directories when
repeating training from scratch.

The evaluated launchers are run_r3_a800.sh and
launch_parallel.sh.

After restoring dependencies, data and pretrained weights,
the preflight checks can be executed using:

    PREFLIGHT_ONLY=1 bash run_r3_a800.sh

The complete experiment matrix can then be launched with:

    GPU_LIST=0 bash launch_parallel.sh

## Third-party implementations

- TransUNet: https://github.com/Beckschen/TransUNet
- Swin-Unet: https://github.com/HuCaoFighting/Swin-Unet
- LGFFM: https://github.com/Saillxl/LGFFM

The original third-party license notices are retained where
available. The revision_adapter directories contain the
dataset-specific integration used in this study.

## Data and model weights

Raw ultrasound images, trained model checkpoints,
pretrained weights and large probability arrays are not
redistributed in this repository.

The archived per-image results support independent
recomputation of the reported statistical analysis.
