#!/usr/bin/env python3
"""Run the frozen Stage151A Source V2 + Pro-2 evaluation in a portable workspace."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.runtime'
os.environ['MARCTTA_RUNTIME'] = str(RUNTIME)
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'third_party')]


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(data_dir):
    data_dir = Path(data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f'Fundus-doFE directory does not exist: {data_dir}')
    with (ROOT/'manifests/dataset_sha256.csv').open(newline='', encoding='utf8') as f:
        for entry in csv.DictReader(f):
            path = data_dir / entry['path']
            if not path.is_file() or checksum(path) != entry['sha256']:
                raise RuntimeError(f'Dataset file missing or checksum mismatch: {path}')
    print('Dataset checksums verified.', flush=True)
    for name, directory in [('source_train.csv', RUNTIME/'repro/manifests'),
                            ('source_valid.csv', RUNTIME/'repro/manifests'),
                            ('N_cd.csv', RUNTIME/'revision/manifests'),
                            ('N_dc.csv', RUNTIME/'revision/manifests')]:
        with (ROOT/'manifests'/name).open(newline='', encoding='utf8') as f:
            reader = csv.DictReader(f); fields = reader.fieldnames; rows = list(reader)
        for row in rows:
            for key in ('image', 'label'):
                path = data_dir / row[key]
                if not path.is_file():
                    raise FileNotFoundError(f'{name}: missing {path}')
                row[key] = str(path)
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / (name + '.tmp')
        with tmp.open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
        tmp.replace(directory/name)
    print(f'Prepared manifests from {data_dir}', flush=True)


def load_runtime():
    import stage101b_3seed_anchor_aware_residual_ccff_v1 as historical
    # Original Stage151A replaces only this assertion, allowing actions to be
    # recomputed with Source V2 instead of enforcing the old-source schedule.
    path = Path(historical.v1.__file__)
    source = path.read_text()
    old = '        if selected_id != expected_action:\n            raise RuntimeError(f"FROZEN_MEMORY_ACTION_MISMATCH:{occurrence_id}:{selected_id}:{expected_action}")'
    new = '        if expected_action != "UNSCHEDULED_DEV128" and selected_id != expected_action:\n            raise RuntimeError(f"FROZEN_MEMORY_ACTION_MISMATCH:{occurrence_id}:{selected_id}:{expected_action}")'
    if source.count(old) != 1:
        raise RuntimeError('Unexpected Stage101A source; refusing to change the schedule guard')
    spec = importlib.util.spec_from_file_location('stage151a_dynamic_source_v2_runtime', path)
    dynamic = importlib.util.module_from_spec(spec); sys.modules[spec.name] = dynamic
    exec(compile(source.replace(old, new), str(path), 'exec'), dynamic.__dict__)
    historical.v1 = dynamic
    return historical


def run(seed, flow, gpu, limit):
    import torch
    h = load_runtime()
    reference = json.loads((ROOT/'reference/source_v2_manifest.json').read_text())
    entry = next(row for row in reference['seeds'] if row['seed'] == seed)
    checkpoint = ROOT/'checkpoints'/f'seed{seed}'/'source.pt'
    for line in (ROOT/'checkpoints/SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        if name.startswith(f'checkpoints/seed{seed}/'):
            path = ROOT/name
            if not path.is_file() or checksum(path) != expected:
                raise RuntimeError(f'Checkpoint or policy checksum mismatch: {path}')
    if checksum(checkpoint) != entry['sha256']:
        raise RuntimeError(f'Source checkpoint checksum mismatch for seed {seed}')
    h.source_model = lambda model_id: {'checkpoint': str(checkpoint), 'seed': seed, 'model_id': model_id}
    memory, anchor_bundle, taus, _schedule = h.load_pro_bundles(seed)
    adapter, anchor, mean, std, shape, stream = h.setup(seed, flow, gpu)
    if len(stream) != 800:
        raise RuntimeError(f'Unexpected stream length: {len(stream)}')
    if limit:
        stream = stream[:limit]
    frozen = []
    start = time.monotonic()
    for index, item in enumerate(stream):
        oid = f'{flow}:{index:03d}'
        raw = h.p3.pressure_loader.load_image(item).to(next(anchor.parameters()).device)
        aligned = h.p3.align_to_source(raw, mean, std)
        fold = int(memory['fold_map'][item['case_id']])
        with torch.inference_mode():
            source = h.p3.to_prob(anchor(aligned))
            result = adapter.step_selected_gt_free(aligned, item['case_id'], source, shape, oid, memory, taus[fold], fold, 'UNSCHEDULED_DEV128')
        selected = result['selected']
        fused = result['base_probability'] if selected is None else selected['probability']
        candidate = result['base_candidate_probability'] if selected is None else selected['candidate_probability']
        final = h.anchor_hard(flow, item['case_id'], fused, result['source_probability'], candidate, shape, anchor_bundle, oid)
        frozen.append((item, final.copy(), {'seed': seed, 'flow': flow, 'stream_index': index, 'domain': item['case_id'].split('/', 1)[0], 'case_id': item['case_id'], 'memory_action': result['selected_id'], 'outer_fold': fold, 'memory_size': len(adapter.pool.name_list)}))
        if (index+1) % 100 == 0 or index+1 == len(stream):
            print(f'M{seed}-{flow} {index+1}/{len(stream)}; metrics deferred; {time.monotonic()-start:.1f}s', flush=True)
    rows = [{**meta, **h.metrics_for(final, h.p3.load_target(item))} for item, final, meta in frozen]
    out = ROOT/'results'; out.mkdir(exist_ok=True)
    suffix = f'_first{limit}' if limit else ''
    path = out/f'm{seed}_{flow.lower()}{suffix}_case_results.csv'
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    metrics = {k: sum(float(r[k]) for r in rows)/len(rows) for k in ('macro','ring','cup','disc','assd')}
    (out/f'm{seed}_{flow.lower()}{suffix}_runtime.json').write_text(json.dumps({'seed':seed, 'flow':flow, 'cases':len(rows), 'elapsed_seconds':time.monotonic()-start, 'metrics':metrics}, indent=2)+'\n')
    print(json.dumps(metrics, indent=2), flush=True)
    if os.environ.get('MARCTTA_TRACE_IMPORTS'):
        loaded = sorted({str(Path(m.__file__).resolve()) for m in list(sys.modules.values()) if getattr(m, '__file__', None) and str(Path(m.__file__).resolve()).startswith(str(ROOT))})
        (out/'loaded_modules.txt').write_text('\n'.join(loaded)+'\n')


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--data-dir', required=True)
    p = sub.add_parser('run'); p.add_argument('--seed', type=int, choices=(1,2,3), required=True); p.add_argument('--flow', choices=('CD','DC'), required=True); p.add_argument('--gpu', type=int, default=0); p.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args.data_dir)
    else:
        if args.limit is not None and not 1 <= args.limit <= 800: parser.error('--limit must be 1..800')
        run(args.seed, args.flow, args.gpu, args.limit)

if __name__ == '__main__': main()
