#!/usr/bin/env python3
"""Optional generic comparison; NOT a replacement for R4-specific backend_agreement metrics.
Usage: python3 scripts/compare_numeric_csv.py results_1.csv results_8.csv
Requires same rows/columns/order and numeric data columns.
"""
import csv, math, sys
from pathlib import Path
if len(sys.argv)!=3: raise SystemExit(__doc__)
def load(path):
    with Path(path).open(newline='') as f:
        reader=csv.reader(f); header=next(reader); rows=list(reader)
    return header,rows
h1,a=load(sys.argv[1]);h2,b=load(sys.argv[2])
if h1!=h2 or len(a)!=len(b): raise SystemExit('FAIL: different CSV structure')
max_abs=0.0;max_rel=0.0;count=0
for line,(x,y) in enumerate(zip(a,b),start=2):
    if len(x)!=len(h1) or len(y)!=len(h1): raise SystemExit(f'FAIL: malformed line {line}')
    for col,(s,t) in enumerate(zip(x,y)):
        try: u,v=float(s),float(t)
        except ValueError:
            if s!=t: raise SystemExit(f'FAIL: string mismatch line {line} col {h1[col]}')
            continue
        if not math.isfinite(u) or not math.isfinite(v): raise SystemExit('FAIL: nonfinite data')
        delta=abs(u-v); max_abs=max(max_abs,delta)
        max_rel=max(max_rel,delta/max(1e-30,abs(u),abs(v)));count+=1
print(f'compared_numeric_values={count} max_absolute_difference={max_abs:.17g} max_relative_difference={max_rel:.17g}')
