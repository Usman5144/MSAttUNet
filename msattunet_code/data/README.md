# Frozen data loader modules

Four original source files were not present in the earlier release candidate archive:
`dataset.py`, `dataset_revision.py`, `manifest.py`, and `pairing.py`.

Run `bash scripts/prepare_from_mac.sh` **on the author’s Mac** before committing.
The script copies these four files from the original local repository (without copying any images or datasets), and stops if any are missing. Do not replace the original data-loading code with unverified reimplementations.
