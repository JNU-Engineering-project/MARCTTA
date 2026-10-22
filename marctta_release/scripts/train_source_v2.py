#!/usr/bin/env python3
"""Train the Stage149B periodic raw checkpoint and source-only BN soup recipe.

This training path has not yet been validated end-to-end against the historical
weights. The included frozen weights remain the authoritative evaluation input.
"""
import argparse
import json
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ['MARCTTA_RUNTIME'] = str(ROOT/'.runtime')
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'third_party')]
import stage149b_source_stability as trainer

p=argparse.ArgumentParser()
p.add_argument('--seed',type=int,choices=(1,3),required=True)
p.add_argument('--gpu',type=int,default=0)
p.add_argument('--epochs',type=int,default=150)
p.add_argument('--output-dir',type=Path,default=ROOT/'training/source_v2')
a=p.parse_args()
if a.epochs < 1 or a.epochs > 150: p.error('epochs must be between 1 and 150')
trainer.OUT=a.output_dir.resolve(); trainer.OUT.mkdir(parents=True,exist_ok=True)
# Historical stage149b's audited gate continued from epoch 100 to 150.
(trainer.OUT/'epoch100_continue.json').write_text(json.dumps({'decision':'CONTINUE','scope':'epoch150'})+'\n')
trainer.train_seed(a.seed,a.gpu,a.epochs)
if a.epochs >= 15:
    print(json.dumps(trainer.make_soup(a.seed,a.gpu),indent=2))
else:
    print('Fewer than three five-epoch checkpoints; no soup generated.')
