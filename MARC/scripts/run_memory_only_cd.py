#!/usr/bin/env python3
"""Run the packaged Seed 1: A/B Memory Pro + native Source Anchor only."""
import argparse, os
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-root',required=True,help='Fundus-doFE root containing Domain1..Domain4')
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--run',action='store_true',help='required acknowledgement for inference execution')
    args=parser.parse_args()
    if not args.run: parser.error('pass --run inside a dedicated tmux session')
    os.environ['MARC_DATA_ROOT']=str(Path(args.data_root).expanduser().resolve())
    package_root=Path(__file__).resolve().parents[1]
    os.environ.setdefault('MARCTTA_RUNTIME',str(package_root/'.runtime_ab_only'))
    from ab_only.run_memory_only_inference import run
    run(1,args.gpu)

if __name__=='__main__':main()
