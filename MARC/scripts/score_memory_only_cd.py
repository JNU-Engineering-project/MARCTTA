#!/usr/bin/env python3
"""Evaluate only after inference_receipt.json and prediction hashes pass."""
import csv,hashlib,json,os,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'manifests/CD_only_M123_1600.csv'
RUN=Path(os.environ.get('MARC_RUN_OUTPUT',str(ROOT/'artifacts/ab_only_rebuild/ablation_seed1/CDONLY_MARCTTA_SEED1_ABL_MEMORY_ONLY'))).expanduser().resolve()
SCORE_OUTPUT=Path(os.environ.get('MARC_SCORE_OUTPUT',str(ROOT/'results'))).expanduser().resolve()
DATA_ROOT=Path(os.environ.get('MARC_DATA_ROOT','')).expanduser()
EXPECTED='4f52a962b313c459cd0d26e254ca43f3f2255bd2a71691b4c8e516d145678afe'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def mean(rows,keys):return {'n':len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in keys}}

def class_dice(predicted, truth):
    denominator = int(predicted.sum() + truth.sum())
    return float(2 * np.logical_and(predicted, truth).sum() / denominator) if denominator else 1.0

def macro_iou(pred,target):
 vals=[]
 for c in (1,2):
  p=pred==c;g=target==c;u=np.logical_or(p,g).sum()
  vals.append(float(np.logical_and(p,g).sum()/u) if u else 1.)
 return float(np.mean(vals))
def main():
 if not os.environ.get('MARC_DATA_ROOT') or not DATA_ROOT.is_dir():raise RuntimeError('SET_MARC_DATA_ROOT_TO_FUNDUS_DOFE_ROOT')
 if sha(MANIFEST)!=EXPECTED:raise RuntimeError('PORTABLE_MANIFEST_HASH_MISMATCH')
 flow=list(csv.DictReader(MANIFEST.open(newline='',encoding='utf8')))
 receipt=json.loads((RUN/'inference_receipt.json').read_text());predfile=RUN/'predictions.npz'
 if receipt.get('steps')!=1600 or receipt.get('unique_cases')!=800 or receipt.get('flow_manifest_sha256')!=EXPECTED:raise RuntimeError('INFERENCE_RECEIPT_FAIL')
 if (receipt.get('memory_pro_enabled') is not True or receipt.get('lvc_enabled') is not False
     or receipt.get('target_gt_read_during_prediction') is not False or receipt.get('blocked_target_gt_paths') != []):
  raise RuntimeError('INFERENCE_PROTOCOL_FAIL')
 if sha(predfile)!=receipt.get('prediction_sha256'):raise RuntimeError('PREDICTION_HASH_FAIL')
 with np.load(predfile,allow_pickle=False) as z:
  ids=z['case_ids'].astype(str).tolist();preds=z['predictions'].astype(np.uint8)
 if ids!=[r['case_id'] for r in flow] or preds.shape!=(1600,320,320):raise RuntimeError('PREDICTION_ALIGNMENT_FAIL')
 # GT is first opened after every inference artifact and receipt has passed verification.
 targets={};gt_hashes={}
 for row in flow:
  image=(DATA_ROOT/row['image']).resolve();mask=image.parent.parent/'mask'/image.name
  if row['domain'] not in ('C','D') or not mask.is_file():raise RuntimeError('TARGET_CASE_OR_MASK_INVALID')
  raw=np.asarray(Image.open(mask).convert('L'),dtype=np.uint8)
  target=np.zeros(raw.shape,np.uint8);target[raw==128]=1;target[raw==0]=2
  if target.shape!=(320,320):target=ndimage.zoom(target,(320/target.shape[0],320/target.shape[1]),order=0).astype(np.uint8)
  targets[row['case_id']]=target;gt_hashes[row['case_id']]=sha(mask)
 sys.path.insert(0,str(ROOT/'src/runtime_support'))
 from surface_metrics_audit import evaluation_columns
 seen=defaultdict(int);rows=[]
 for step,(item,pred) in enumerate(zip(flow,preds)):
  cid=item['case_id'];seen[cid]+=1;target=targets[cid]
  rim=class_dice(pred==1,target==1);cup=class_dice(pred==2,target==2)
  surface=evaluation_columns(pred,target)
  rows.append({'step':step,'case_id':cid,'domain':item['domain'],'visit':seen[cid],
    'od_dice':rim,'oc_dice':cup,'macro_dice':(rim+cup)/2,
    'macro_iou':macro_iou(pred,target),'assd':float(surface['surface_assd_equal_legacy_regions'])})
 keys=('od_dice','oc_dice','macro_dice','macro_iou','assd')
 summaries={d:mean([r for r in rows if r['domain']==d],keys) for d in ('C','D')}
 summaries['CD_equal_domain']={k:(summaries['C'][k]+summaries['D'][k])/2 for k in keys}
 summaries['first_visit']=mean([r for r in rows if r['visit']==1],keys)
 summaries['second_visit']=mean([r for r in rows if r['visit']==2],keys)
 out=SCORE_OUTPUT;out.mkdir(parents=True,exist_ok=True)
 per=out/'seed1_memory_only_per_case.csv'
 with per.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 result={'configuration':'A/B-only Memory Pro + native fixed Source Anchor; upgraded LVC HGB off',
  'manifest_sha256':EXPECTED,'inference_receipt_sha256':sha(RUN/'inference_receipt.json'),
  'prediction_sha256':sha(predfile),'metrics':summaries,'target_mask_sha256':gt_hashes,
  'per_case_csv':str(per.resolve()),'score_after_inference_only':True}
 path=out/'seed1_memory_only_metrics.json';path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps({'metrics_json':str(path.resolve()),'per_case_csv':str(per.resolve()),'metrics':summaries},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
