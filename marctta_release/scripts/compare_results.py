#!/usr/bin/env python3
"""Compare all six complete flows against the frozen Stage151A case records."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
with (ROOT/'reference/full400_case_results.csv').open(newline='') as f:
    reference = {(int(r['seed']), r['flow'], int(r['stream_index'])): r for r in csv.DictReader(f)}
all_means = []
report = []
for seed in (1,2,3):
    for flow in ('CD','DC'):
        path = ROOT/'results'/f'm{seed}_{flow.lower()}_case_results.csv'
        if not path.is_file():
            raise SystemExit(f'Missing complete flow: {path}')
        with path.open(newline='') as f: rows = list(csv.DictReader(f))
        if len(rows) != 800: raise SystemExit(f'{path}: expected 800 cases, found {len(rows)}')
        max_error = 0.0
        mismatched_actions = 0
        for i,row in enumerate(rows):
            old = reference[(seed,flow,i)]
            if row['case_id'] != old['case_id'] or int(row['stream_index']) != i:
                raise SystemExit(f'{path}: case order mismatch at {i}')
            mismatched_actions += row['memory_action'] != old['memory_action']
            for k in ('macro','ring','cup','assd'):
                max_error = max(max_error, abs(float(row[k])-float(old[k])))
            max_error = max(max_error, abs(float(row['disc'])-float(old['full_disc'])))
        avg = sum(float(x['macro']) for x in rows)/len(rows)
        all_means.append(avg)
        report.append({'seed':seed,'flow':flow,'macro':avg,'max_case_metric_abs_error':max_error,'memory_action_mismatches':mismatched_actions})
mean = sum(all_means)/len(all_means)
payload = {'mean_macro': mean, 'mean_percent': 100*mean, 'reference_macro':0.8423959591037029, 'flows':report}
(ROOT/'results/comparison.json').write_text(json.dumps(payload, indent=2)+'\n')
print(json.dumps(payload,indent=2))
if abs(mean-payload['reference_macro']) > 1e-6:
    raise SystemExit('Mean deviates from reference by more than 1e-6.')
if any(r['max_case_metric_abs_error'] > 1e-5 or r['memory_action_mismatches'] for r in report):
    raise SystemExit('Some cases differ from the original reference; inspect comparison.json.')
print('All six flows match the reference within the stated tolerances.')
