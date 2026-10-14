#!/usr/bin/env bash
set -euo pipefail

# Run from any directory; copies code only, never raw images/masks.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FROZEN_SRC="${1:-$HOME/Desktop/MSAttUNet_revision_ready/code/src}"

echo "Repository: $REPO_ROOT"
echo "Original source: $FROZEN_SRC"
for file in dataset.py dataset_revision.py manifest.py pairing.py; do
    if [[ ! -f "$FROZEN_SRC/data/$file" ]]; then
        echo "ERROR: Missing original loader: $FROZEN_SRC/data/$file" >&2
        echo "No files copied or repository published. Locate code/src/data and rerun:" >&2
        echo "    bash scripts/prepare_from_mac.sh /actual/path/to/code/src" >&2
        exit 2
    fi
done
for file in dataset.py dataset_revision.py manifest.py pairing.py; do
    cp "$FROZEN_SRC/data/$file" "$REPO_ROOT/msattunet_code/data/$file"
done

python3 "$REPO_ROOT/scripts/check_release.py" --root "$REPO_ROOT"
echo 'READY FOR HUMAN REVIEW: frozen data loading code copied and static checks passed.'
echo 'The full model inference and training pipeline have NOT yet been executed on this machine.'
