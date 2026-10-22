import csv
import hashlib
import json
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

class ReleaseIntegrity(unittest.TestCase):
    def test_all_frozen_assets_match_hashes(self):
        for row in (ROOT/'checkpoints/SHA256SUMS').read_text().splitlines():
            expected, name = row.split('  ',1)
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), expected)
    def test_fixed_target_streams_and_reference(self):
        seen=set()
        with (ROOT/'reference/full400_case_results.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                key=(int(row['seed']),row['flow'],int(row['stream_index']))
                self.assertNotIn(key,seen);seen.add(key)
        self.assertEqual(len(seen),4800)
        for flow in ('cd','dc'):
            with (ROOT/f'manifests/N_{flow}.csv').open(newline='') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),800)
            self.assertTrue(all(not Path(r['image']).is_absolute() and not Path(r['label']).is_absolute() for r in rows))
    def test_source_checkpoints_match_original_freeze(self):
        ref=json.loads((ROOT/'reference/source_v2_manifest.json').read_text())
        for item in ref['seeds']:
            path=ROOT/'checkpoints'/f"seed{item['seed']}"/'source.pt'
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),item['sha256'])

if __name__=='__main__': unittest.main()
