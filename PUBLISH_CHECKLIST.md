# Prepublication checklist

- [ ] Run `bash scripts/prepare_from_mac.sh` to restore the original data loader sources.
- [ ] Run `python3 scripts/check_release.py`; confirm all paths and split sizes.
- [ ] Verify Keras/TensorFlow dependency versions using the original training environment.
- [ ] Run model construction / 1-step smoke inference if available; label results as smoke only.
- [ ] Check `git status` and `git diff --cached --stat` before pushing; never include raw datasets, masks, checkpoints, SSH keys, private logs.
- [ ] Confirm licensing and institutional permission before choosing open-source license.
- [ ] Create the GitHub repository **privately first**, verify uploaded files, then set public.
- [ ] Add actual public GitHub URL to manuscript and reviewer response **after** GitHub verifies accessible.
- [ ] Clarify that the PyTorch pretrained baseline adapters are not bundled (if this remains the case).
- [ ] Consider a clean-clone smoke test on another environment for full reproducibility.
