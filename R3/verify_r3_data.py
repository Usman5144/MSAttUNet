#!/usr/bin/env python3
import csv,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
with (root/'r3_audit/retained_inventory.csv').open(newline='') as f:rows=list(csv.DictReader(f))
verified={}
for r in rows:
    for kind in ('image','mask'):
        rel=r[kind];expected=r[kind+'_sha256'];p=root/rel
        if rel not in verified:
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            if h!=expected:raise ValueError(f'Content mismatch: {rel}')
            verified[rel]=h
        elif verified[rel]!=expected:raise ValueError(f'Conflicting expected hashes: {rel}')
print('PASS: retained source files match original audit:',len(verified))
