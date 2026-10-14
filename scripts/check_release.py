#!/usr/bin/env python3
"""Static preflight only: this does not claim an end-to-end training reproduction."""
import argparse, json, pathlib, ast, re, sys

p=argparse.ArgumentParser();p.add_argument('--root', default='.');a=p.parse_args()
r=pathlib.Path(a.root).expanduser().resolve()
required=['dataset.py','dataset_revision.py','manifest.py','pairing.py']
missing=[f for f in required if not (r/'msattunet_code'/'data'/f).is_file()]
if missing:
    print('STOP: missing original data loaders:',', '.join(missing))
    print('Run: bash scripts/prepare_from_mac.sh')
    sys.exit(2)
files=list((r/'msattunet_code').rglob('*.py'))
for source in files:
    text=source.read_text(encoding='utf-8')
    try: ast.parse(text,filename=str(source))
    except SyntaxError as e: raise SystemExit(f'BAD PYTHON SOURCE: {source}: {e}')
    bad=[]
    for pattern in (r'/Users/[^\s\"\']+',r'/root/[^\s\"\']+',r'ghp_[A-Za-z0-9]+',r'github_pat_[A-Za-z0-9_]+',r'sk-[A-Za-z0-9]{20,}'):
        if re.search(pattern,text): bad.append(pattern)
    if bad:raise SystemExit(f'STOP: inspect private paths / possible tokens in {source} ({bad})')
print(f'PASS: parsed {len(files)} Python files; no flagged machine-specific paths or known token patterns')
expected={
  'busi_stratified_seed42.json': (546,156,78),
  'ddti_grouped_seed42.json': (344,87,47),
  'tn3k_fold0_official_test.json': (2303,576,614),
}
for name,counts in expected.items():
    data=json.loads((r/'splits_portable'/name).read_text())
    actual=tuple(len(data[k]) for k in ('train','val','test'))
    if actual!=counts: raise SystemExit(f'STOP: {name} expected {counts}, got {actual}')
    for group in ('train','val','test'):
        for rec in data[group]:
            for key in ('image','mask'):
                path=pathlib.PurePosixPath(rec[key])
                if path.is_absolute() or '..' in path.parts:
                    raise SystemExit(f'STOP: unexpected dataset path in {name}: {rec[key]}')
    print(f'PASS: {name}: train/val/test {actual}')
print('PASS: static release checks completed. Runtime/model verification must be done separately.')
