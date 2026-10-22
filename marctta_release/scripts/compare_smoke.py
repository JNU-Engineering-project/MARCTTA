#!/usr/bin/env python3
"""Check a short sequential smoke run against the frozen case-level record."""
import argparse, csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(1,2,3),required=True);p.add_argument('--flow',choices=('CD','DC'),required=True);p.add_argument('--limit',type=int,required=True)
a=p.parse_args()
if not 1<=a.limit<=800: p.error('limit must be between 1 and 800')
with (ROOT/'reference/full400_case_results.csv').open(newline='') as f:
    expected=[r for r in csv.DictReader(f) if int(r['seed'])==a.seed and r['flow']==a.flow][:a.limit]
path=ROOT/'results'/f'm{a.seed}_{a.flow.lower()}_first{a.limit}_case_results.csv'
with path.open(newline='') as f: rows=list(csv.DictReader(f))
if len(rows)!=a.limit:raise SystemExit(f'Expected {a.limit} rows; got {len(rows)}')
max_error=0.; mismatches=0
for i,(row,ref) in enumerate(zip(rows,expected)):
    if row['case_id']!=ref['case_id'] or int(row['stream_index'])!=i:raise SystemExit(f'Case order mismatch at {i}')
    mismatches+=row['memory_action']!=ref['memory_action']
    for k in ('macro','ring','cup','assd'):max_error=max(max_error,abs(float(row[k])-float(ref[k])))
    max_error=max(max_error,abs(float(row['disc'])-float(ref['full_disc'])))
print(f'Cases: {len(rows)}; non-KEEP actions: {sum(r["memory_action"]!="KEEP" for r in rows)}; action mismatches: {mismatches}; max metric error: {max_error:.9g}')
if mismatches or max_error>1e-5:raise SystemExit('Smoke result differs from reference')
