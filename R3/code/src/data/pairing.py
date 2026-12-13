from __future__ import annotations
from pathlib import Path
from typing import List, Tuple


def build_pairs(data_root: str, image_exts: list[str], mask_suffixes: list[str]) -> list[tuple[str, str]]:
    root = Path(data_root)
    all_files = [p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in set(e.lower() for e in image_exts)]
    image_files: List[Path] = []
    mask_files: List[Path] = []

    for p in all_files:
        stem = p.stem.lower()
        if any(sfx in stem for sfx in [s.lower() for s in mask_suffixes]):
            mask_files.append(p)
        else:
            image_files.append(p)

    def normalize_key(path: Path) -> str:
        stem = path.stem.lower()
        for sfx in mask_suffixes:
            stem = stem.replace(sfx.lower(), '')
        stem = stem.replace('__', '_').replace('--', '-')
        return f"{path.parent.name.lower()}::{stem.strip()}"

    mask_map = {normalize_key(m): m for m in mask_files}
    pairs: List[Tuple[str, str]] = []
    for img in image_files:
        key = normalize_key(img)
        if key in mask_map:
            pairs.append((str(img), str(mask_map[key])))

    return sorted(pairs)
