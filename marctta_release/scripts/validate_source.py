#!/usr/bin/env python3
"""Evaluate a source checkpoint with the frozen Stage149A per-image validation rule."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ['MARCTTA_RUNTIME'] = str(ROOT/'.runtime')
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'third_party')]
from robustbench.seg_net.unet import UNet

p = argparse.ArgumentParser()
p.add_argument('--seed', type=int, choices=(1,2,3), required=True)
p.add_argument('--checkpoint', type=Path)
p.add_argument('--gpu', type=int, default=0)
p.add_argument('--tolerance', type=float, default=1e-5, help='absolute Dice tolerance; default accommodates the documented source-validation environment difference')
a = p.parse_args()
checkpoint = a.checkpoint or ROOT/'checkpoints'/f'seed{a.seed}'/'source.pt'
with (ROOT/'.runtime/repro/manifests/source_valid.csv').open(newline='') as f: rows = list(csv.DictReader(f))
params = {'in_chns':3,'ft_chns':[16,32,64,128,256],'dropout_p':[0,0,0.3,0.4,0.5],'n_classes':3,'bilinear':True,'deep_supervise':False,'lr':1e-3,'up_mode':'upsample'}
device = torch.device(f'cuda:{a.gpu}')
model = UNet(params).to(device)
payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
model.load_state_dict(payload.get('model', payload.get('state_dict')), strict=True); model.eval()
metrics=[]
with torch.inference_mode():
    for row in rows:
        im=np.asarray(Image.open(row['image']).convert('RGB'),dtype=np.float32)
        im=ndimage.zoom(im,(320/im.shape[0],320/im.shape[1],1),order=2)[:320,:320,:]
        x=torch.from_numpy(np.transpose(im/127.5-1.,(2,0,1)).astype(np.float32)[None]).to(device)
        pred=model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)
        mask=np.asarray(Image.open(row['label']).convert('RGB'))
        mask=ndimage.zoom(mask,(320/mask.shape[0],320/mask.shape[1],1),order=0)[:320,:320,0].copy()
        mask[mask==0]=2;mask[mask==255]=0;mask[mask==128]=1
        scores=[float((2*np.logical_and(pred==c,mask==c).sum()+1e-8)/((pred==c).sum()+(mask==c).sum()+1e-8)) for c in (1,2)]
        metrics.append(scores)
result={'seed':a.seed,'checkpoint':str(checkpoint),'cases':len(rows),'ring':float(np.mean([x[0] for x in metrics])),'cup':float(np.mean([x[1] for x in metrics])),'macro':float(np.mean(metrics))}
if a.checkpoint is None:
    original=json.loads((ROOT/'reference/source_v2_manifest.json').read_text())
    result['reference_macro']=next(v['source_val']['macro'] for v in original['seeds'] if v['seed']==a.seed)
    result['absolute_error']=abs(result['macro']-result['reference_macro'])
print(json.dumps(result,indent=2))
if a.checkpoint is None and result['absolute_error']>a.tolerance: raise SystemExit('Source validation differs from the recorded result')
