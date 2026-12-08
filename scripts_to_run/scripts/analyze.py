#!/usr/bin/env python3
import csv, json, math, statistics, sys
from collections import defaultdict
from pathlib import Path
if len(sys.argv) != 3:
    raise SystemExit('usage: python3 scripts/analyze.py timings.csv output_dir')
source = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
data = defaultdict(list)
with source.open(newline='') as f:
    for row in csv.DictReader(f):
        n, t = int(row['threads']), float(row['time_seconds'])
        if n < 1 or not math.isfinite(t) or t <= 0: raise ValueError(f'bad row: {row}')
        data[n].append(t)
if not data or 1 not in data: raise ValueError('baseline p=1 missing')
if len({len(v) for v in data.values()}) != 1: raise ValueError('unequal repeat counts')
base = statistics.mean(data[1]); report = []
for n in sorted(data):
    arr = data[n]; avg = statistics.mean(arr)
    report.append(dict(threads=n, repeats=len(arr), mean_seconds=avg,
                       min_seconds=min(arr), max_seconds=max(arr),
                       stdev_seconds=statistics.stdev(arr) if len(arr)>1 else 0,
                       speedup=base/avg, efficiency=base/avg/n, raw_seconds=arr))
with (out/'summary.csv').open('w', newline='') as f:
    fieldnames=['threads','repeats','mean_seconds','min_seconds','max_seconds','stdev_seconds','speedup','efficiency']
    w=csv.DictWriter(f, fieldnames=fieldnames); w.writeheader()
    for r in report: w.writerow({k:r[k] for k in fieldnames})
(out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print('threads  mean(s)   speedup   efficiency  stdev(s)')
for r in report:
    print(f"{r['threads']:7d} {r['mean_seconds']:8.4f} {r['speedup']:9.3f} {r['efficiency']:12.3%} {r['stdev_seconds']:9.4f}")
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=[r['threads'] for r in report]
    for filename, measured, ideal, ylabel in [
        ('speedup.png',[r['speedup'] for r in report],x,'Speedup'),
        ('efficiency.png',[r['efficiency'] for r in report],[1]*len(x),'Efficiency')]:
        fig, ax=plt.subplots()
        ax.plot(x,measured,marker='o',label='Measured')
        ax.plot(x,ideal,linestyle='--',label='Ideal')
        ax.set_xticks(x);ax.set_xlabel('Rayon threads');ax.set_ylabel(ylabel)
        ax.grid(True,alpha=.3);ax.legend();fig.tight_layout()
        fig.savefig(out/filename,dpi=180);plt.close(fig)
except ImportError:
    print('matplotlib unavailable: summary.csv and summary.json are ready; generate PNG locally')
