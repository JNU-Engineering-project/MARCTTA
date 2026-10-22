#!/usr/bin/env python3
"""Run all six independently reset evaluation flows and compare with reference."""
import argparse
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('--gpu',type=int,default=0)
a = p.parse_args()
for seed in (1,2,3):
    for flow in ('CD','DC'):
        subprocess.run([sys.executable,str(ROOT/'scripts/run_flow.py'),'run','--seed',str(seed),'--flow',flow,'--gpu',str(a.gpu)],cwd=ROOT,check=True)
subprocess.run([sys.executable,str(ROOT/'scripts/compare_results.py')],cwd=ROOT,check=True)
