#!/usr/bin/env python3
"""Stage149B unified source-only retraining with periodic, EMA, and raw soup."""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, os, random, shutil, time
from pathlib import Path
import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler, Subset

from table2_train_source import (ROOT as SOURCE_ROOT, MANIFESTS, FundusDataset,
    balanced_epoch_indices, build_model, seed_everything)
from robustbench.losses import DiceLoss

REPO=Path(__file__).resolve().parents[1]
OUT=REPO/'artifacts/stage149b_source_training_stability_pro'
SEEDS=(1,2,3); PERIOD=5; TOP_K=3; EMA_DECAY=.999; BATCH=12; EPOCHS=200
WORKERS=4
TRAIN_MANIFEST=MANIFESTS/'source_train.csv'; VALID_MANIFEST=MANIFESTS/'source_valid.csv'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def dump(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
def write_csv(path,rows):
    rows=list(rows); path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: path.write_text(''); return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader(); w.writerows(rows)
def class_dice(pred,target,c):
    p=pred==c; g=target==c
    return float((2*np.logical_and(p,g).sum()+1e-5)/(p.sum()+g.sum()+1e-5))
@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); vals={'A':{'ring':[],'cup':[],'disc':[],'assd':[]},'B':{'ring':[],'cup':[],'disc':[],'assd':[]}}
    for b in loader:
        x=b['image'].to(device,non_blocking=True); y=b['label'][:,0].numpy()
        pred=model(x).argmax(1).cpu().numpy()
        domains=b['domain']
        for i,d in enumerate(domains):
            r=class_dice(pred[i],y[i],1); c=class_dice(pred[i],y[i],2)
            pp=pred[i]>0; gg=y[i]>0
            full=float((2*np.logical_and(pp,gg).sum()+1e-5)/(pp.sum()+gg.sum()+1e-5))
            pe=pp ^ ndimage.binary_erosion(pp); ge=gg ^ ndimage.binary_erosion(gg)
            if pe.any() and ge.any():
                dist=np.r_[ndimage.distance_transform_edt(~ge)[pe],ndimage.distance_transform_edt(~pe)[ge]]
                assd=float(dist.mean())
            else: assd=float('nan')
            for k,v in [('ring',r),('cup',c),('disc',full),('assd',assd)]: vals[d][k].append(v)
    m={}
    for k in ('ring','cup','disc','assd'):
        a=np.mean(vals['A'][k]); b=np.mean(vals['B'][k]); m[k]=float((a+b)/2)
    m['macro']=float((m['ring']+m['cup'])/2)
    m.update({'raw_A_ring':float(np.mean(vals['A']['ring'])),'raw_A_cup':float(np.mean(vals['A']['cup'])),'raw_B_ring':float(np.mean(vals['B']['ring'])),'raw_B_cup':float(np.mean(vals['B']['cup']))})
    return m
def update_ema(ema,raw,decay):
    rp=dict(raw.named_parameters()); ep=dict(ema.named_parameters())
    for n,p in ep.items(): p.mul_(decay).add_(rp[n].detach(),alpha=1-decay)
    # Keep norm buffers aligned with the live trajectory; never average integer buffers.
    rb=dict(raw.named_buffers()); eb=dict(ema.named_buffers())
    for n,b in eb.items(): b.copy_(rb[n])
def state_cpu(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def checkpoint_payload(epoch,model,optimizer,ema,raw_macro,ema_macro):
    return {'epoch':epoch,'model':state_cpu(model),'optimizer':optimizer.state_dict(),
            'ema_model':state_cpu(ema),'raw_source_val_macro':float(raw_macro),
            'ema_source_val_macro':float(ema_macro),
            'python_rng_state':random.getstate(),'numpy_rng_state':np.random.get_state(),
            'torch_rng_state':torch.get_rng_state(),
            'cuda_rng_state_all':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

class MutableEpochSampler(Sampler):
    """Sequential deterministic epoch indices, mutable between fully consumed epochs."""
    def __init__(self,indices): self.indices=list(indices)
    def __iter__(self): return iter(self.indices)
    def __len__(self): return len(self.indices)

def loader_kwargs(workers=WORKERS):
    kw={'num_workers':workers,'pin_memory':True}
    if workers:
        kw.update(persistent_workers=True,prefetch_factor=2)
    return kw

def restore_rng(ck):
    if ck.get('python_rng_state') is not None: random.setstate(ck['python_rng_state'])
    if ck.get('numpy_rng_state') is not None: np.random.set_state(ck['numpy_rng_state'])
    if ck.get('torch_rng_state') is not None: torch.set_rng_state(ck['torch_rng_state'])
    if ck.get('cuda_rng_state_all') is not None: torch.cuda.set_rng_state_all(ck['cuda_rng_state_all'])
def prune_periodic(folder,inventory,keep_recent=True):
    ranked=sorted(inventory,key=lambda r:(-r['raw_source_val_macro'],r['epoch']))[:5]
    keep={r['path'] for r in ranked}
    if keep_recent: keep.update(r['path'] for r in sorted(inventory,key=lambda r:r['epoch'])[-5:])
    for r in inventory:
        if r['path'] not in keep:
            p=folder/r['path']
            if p.exists(): p.unlink()
    return inventory
def calibrate_bn(model,train_loader,device):
    model.eval().requires_grad_(False)
    bns=[m for m in model.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)]
    for b in bns:
        b.track_running_stats=True; b.running_mean.zero_(); b.running_var.fill_(1); b.num_batches_tracked.zero_(); b.momentum=None; b.train()
    with torch.no_grad():
        for b in train_loader: model(b['image'].to(device,non_blocking=True))
    model.eval()
    return len(bns)
def run_sanity(seed,gpu,epochs):
    seed_everything(seed); device=torch.device(f'cuda:{gpu}')
    td=FundusDataset(TRAIN_MANIFEST); vd=FundusDataset(VALID_MANIFEST)
    vl=DataLoader(vd,batch_size=BATCH,shuffle=False,num_workers=0)
    model=build_model(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3,betas=(.9,.999)); loss_fn=DiceLoss(3).to(device)
    rows=[]
    for epoch in range(epochs):
        inds=balanced_epoch_indices(td.rows,seed+epoch)
        loader=DataLoader(Subset(td,inds),batch_size=BATCH,shuffle=False,num_workers=0)
        model.train(); total=0.; count=0
        for b in loader:
            x=b['image'].to(device); y=b['label'].to(device); opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y,softmax=True,one_hot=True); loss.backward(); opt.step(); total+=loss.item()*x.size(0);count+=x.size(0)
        met=evaluate(model,vl,device); rows.append({'epoch':epoch+1,'train_loss':total/count,**met})
    return rows
def evaluate_formal(seed,gpu):
    device=torch.device(f'cuda:{gpu}'); p=SOURCE_ROOT/'outputs'/f'source_train_seed{seed}'/'best.pth'
    ck=torch.load(p,map_location='cpu',weights_only=False); model=build_model(device); model.load_state_dict(ck['model'],strict=True)
    vd=FundusDataset(VALID_MANIFEST); met=evaluate(model,DataLoader(vd,batch_size=BATCH,shuffle=False,num_workers=0),device)
    return {'seed':seed,'checkpoint':str(p),'checkpoint_sha256':sha(p),'checkpoint_epoch':ck['record']['epoch'],'source_val':met}
def train_seed(seed,gpu,epochs=EPOCHS):
    seed_everything(seed); device=torch.device(f'cuda:{gpu}')
    folder=OUT/f'seed{seed}'; periodic=folder/'periodic';periodic.mkdir(parents=True,exist_ok=True)
    td=FundusDataset(TRAIN_MANIFEST); vd=FundusDataset(VALID_MANIFEST)
    vl=DataLoader(vd,batch_size=BATCH,shuffle=False,**loader_kwargs())
    sampler=MutableEpochSampler([])
    tl=DataLoader(td,batch_size=BATCH,sampler=sampler,**loader_kwargs())
    model=build_model(device); ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3,betas=(.9,.999)); loss_fn=DiceLoss(3).to(device)
    curve_path=OUT/f'source_training_curve_M{seed}.csv'
    curves=list(csv.DictReader(curve_path.open())) if curve_path.exists() else []
    curves=[{k:(int(v) if k in ('epoch','optimizer_steps') else (float(v) if v not in ('',None) else None)) for k,v in r.items()} for r in curves]
    latest=folder/'latest.pt'; start_epoch=0
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model'],strict=True); ema.load_state_dict(ck['ema_model'],strict=True)
        opt.load_state_dict(ck['optimizer']); start_epoch=int(ck['epoch']); restore_rng(ck)
        print(f'RESUME seed={seed} from_epoch={start_epoch} optimizer_restored=YES ema_restored=YES rng_state={"YES" if ck.get("torch_rng_state") is not None else "REINITIALIZED"}',flush=True)
    raw_best_ck=torch.load(folder/'raw_best.pt',map_location='cpu',weights_only=False) if (folder/'raw_best.pt').exists() else None
    ema_best_ck=torch.load(folder/'ema_best.pt',map_location='cpu',weights_only=False) if (folder/'ema_best.pt').exists() else None
    raw_best=float(raw_best_ck['source_val']['macro']) if raw_best_ck else -1.; raw_best_epoch=int(raw_best_ck['epoch']) if raw_best_ck else None
    ema_best=float(ema_best_ck['source_val']['macro']) if ema_best_ck else -1.; ema_best_epoch=int(ema_best_ck['epoch']) if ema_best_ck else None
    if raw_best_ck: torch.save(raw_best_ck,folder/'raw_best.pt')
    if ema_best_ck: torch.save(ema_best_ck,folder/'ema_best.pt')
    top_inventory=read_rank(folder); start=time.time()
    for epoch in range(start_epoch+1,epochs+1):
        inds=balanced_epoch_indices(td.rows,seed+(epoch-1)); sampler.indices=list(inds)
        model.train(); loss_sum=0.;samples=0; train_start=time.time()
        for b in tl:
            x=b['image'].to(device,non_blocking=True); y=b['label'].to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True); loss=loss_fn(model(x),y,softmax=True,one_hot=True)
            if not torch.isfinite(loss): raise RuntimeError(f'nonfinite loss seed={seed} epoch={epoch}')
            loss.backward();opt.step();loss_sum+=float(loss.item())*x.size(0);samples+=x.size(0)
            update_ema(ema,model,EMA_DECAY)
        train_seconds=time.time()-train_start
        validate=(epoch%PERIOD==0)
        raw=em=None; validation_seconds=0.
        if validate:
            val_start=time.time(); raw=evaluate(model,vl,device); em=evaluate(ema,vl,device); validation_seconds=time.time()-val_start
            if raw['macro']>raw_best:
                raw_best=raw['macro'];raw_best_epoch=epoch;torch.save({'epoch':epoch,'model':state_cpu(model),'source_val':raw},folder/'raw_best.pt')
            if em['macro']>ema_best:
                ema_best=em['macro'];ema_best_epoch=epoch;torch.save({'epoch':epoch,'ema_model':state_cpu(ema),'source_val':em,'ema_decay':EMA_DECAY},folder/'ema_best.pt')
        row={'epoch':epoch,'train_loss':loss_sum/samples,'raw_macro':raw['macro'] if raw else None,'ema_macro':em['macro'] if em else None,
             'raw_ring':raw['ring'] if raw else None,'ema_ring':em['ring'] if em else None,'raw_cup':raw['cup'] if raw else None,'ema_cup':em['cup'] if em else None,
             'raw_disc':raw['disc'] if raw else None,'ema_disc':em['disc'] if em else None,'raw_assd':raw['assd'] if raw else None,'ema_assd':em['assd'] if em else None,
             'train_seconds':train_seconds,'validation_seconds':validation_seconds,'epoch_wall_seconds':train_seconds+validation_seconds,
             'eta_seconds_remaining':(train_seconds+validation_seconds)*(epochs-epoch),'optimizer_steps':epoch*len(tl)}
        curves.append(row); write_csv(curve_path,curves)
        if epoch%PERIOD==0:
            free_gib=shutil.disk_usage(OUT).free/(1024**3)
            if free_gib<5: raise RuntimeError(f'HARD_STOP disk free {free_gib:.2f} GiB < 5 GiB')
            name=f'epoch_{epoch:03d}.pt'; path=periodic/name
            torch.save({'epoch':epoch,'model':state_cpu(model),'raw_source_val_macro':raw['macro']},path)
            top_inventory=[r for r in top_inventory if int(r['epoch'])!=epoch]
            top_inventory.append({'epoch':epoch,'path':f'periodic/{name}','raw_source_val_macro':raw['macro']})
            top_inventory=prune_periodic(folder,top_inventory,keep_recent=free_gib>=8)
        tmp=folder/'latest.pt.tmp';torch.save(checkpoint_payload(epoch,model,opt,ema,raw['macro'] if raw else np.nan,em['macro'] if em else np.nan),tmp);os.replace(tmp,latest)
        with (OUT/'run.log').open('a') as f:f.write(f'SEED={seed} GPU={gpu} EPOCH={epoch}/{epochs} RAW={raw["macro"]:.6f} EMA={em["macro"]:.6f} loss={loss_sum/samples:.6f} train_s={train_seconds:.2f} val_s={validation_seconds:.2f}\n' if validate else f'SEED={seed} GPU={gpu} EPOCH={epoch}/{epochs} VAL=SKIP loss={loss_sum/samples:.6f} train_s={train_seconds:.2f} val_s=0\n')
        print(f'SEED={seed} GPU={gpu} EPOCH={epoch}/{epochs} TRAIN_S={train_seconds:.2f} VAL_S={validation_seconds:.2f} '+(f'RAW={raw["macro"]:.6f} EMA={em["macro"]:.6f}' if validate else 'VALIDATION=SKIP'),flush=True)
        if epoch in (50,100,150,200):
            soup=make_soup(seed,gpu) if len(read_rank(folder))>=3 else None
            raw_formal=[.840206,.829321][0 if seed==1 else 1] if seed in (1,3) else None
            progress={'seed':seed,'epoch':epoch,'raw_best_epoch':raw_best_epoch,'raw_best_macro':raw_best,
              'ema_best_epoch':ema_best_epoch,'ema_best_macro':ema_best,'top3_soup_available':soup is not None,
              'soup_macro':soup['source_val']['macro'] if soup else None,
              'formal_source_macro_stage149a':raw_formal,
              'raw_best_gain_pt_vs_stage149a_formal':(raw_best-raw_formal)*100 if raw_formal is not None else None,
              'ema_best_gain_pt_vs_stage149a_formal':(ema_best-raw_formal)*100 if raw_formal is not None else None,
              'soup_gain_pt_vs_stage149a_formal':(soup['source_val']['macro']-raw_formal)*100 if soup and raw_formal is not None else None,
              'elapsed_seconds':time.time()-start,'train_seconds_last_epoch':train_seconds,'validation_seconds_last_epoch':validation_seconds}
            dump(OUT/f'progress_M{seed}_{epoch}.json',progress)
            if epoch==100:
                barrier=OUT/'epoch100_continue.json'
                print(f'GATE_WAIT seed={seed} epoch=100',flush=True)
                while not barrier.exists(): time.sleep(2)
                decision=json.loads(barrier.read_text())
                if decision.get('decision')=='HARD_STOP': print(f'GATE_HARD_STOP seed={seed} epoch=100',flush=True); break
    rank=[]
    selected={r['epoch'] for r in sorted(top_inventory,key=lambda r:(-r['raw_source_val_macro'],r['epoch']))[:3]}
    for r in curves:
        ep=int(r['epoch']); saved=(ep%PERIOD==0 and (periodic/f'epoch_{ep:03d}.pt').exists())
        rank.append({'epoch':ep,'path':(f'periodic/epoch_{ep:03d}.pt' if saved else ('raw_best.pt' if ep==raw_best_epoch else ('ema_best.pt' if ep==ema_best_epoch else 'NOT_RETAINED'))),
            'raw_source_val_macro':r['raw_macro'],'selected_for_top3':bool(ep in selected),'is_raw_best':bool(ep==raw_best_epoch),'is_ema_best':bool(ep==ema_best_epoch),'periodic_checkpoint_retained':bool(saved)})
    write_csv(OUT/f'checkpoint_rank_seed{seed}.csv',rank)
    return curves,top_inventory
def make_soup(seed,gpu):
    device=torch.device(f'cuda:{gpu}');folder=OUT/f'seed{seed}';inv=read_rank(folder)
    selected=sorted(inv,key=lambda r:(-r['raw_source_val_macro'],r['epoch']))[:3]
    models=[torch.load(folder/r['path'],map_location='cpu',weights_only=False)['model'] for r in selected]
    base=build_model(device); dst=base.state_dict()
    for n,p in base.named_parameters(): p.data.copy_(sum(st[n].float() for st in models)/3.)
    # Reset all BN buffers; these are recalibrated below from fixed source-train data.
    for m in base.modules():
        if isinstance(m,nn.modules.batchnorm._BatchNorm):
            m.track_running_stats=True;m.running_mean.zero_();m.running_var.fill_(1);m.num_batches_tracked.zero_()
    ph=lambda: hashlib.sha256(b''.join(p.detach().cpu().contiguous().numpy().tobytes() for p in base.parameters())).hexdigest()
    before=ph(); nbn=calibrate_bn(base,DataLoader(FundusDataset(TRAIN_MANIFEST),batch_size=BATCH,shuffle=False,num_workers=0),device); after=ph()
    val=evaluate(base,DataLoader(FundusDataset(VALID_MANIFEST),batch_size=BATCH,shuffle=False,num_workers=0),device)
    out={'epoch_checkpoints':[r['epoch'] for r in selected],'source_val':val,'bn_modules_recalibrated':nbn,
         'parameter_sha256_before_calibration':before,'parameter_sha256_after_calibration':after,
         'parameters_unchanged':before==after,'bn_buffers_recalibrated_source_only':True}
    torch.save({'model':state_cpu(base),'source_val':val,'soup':out},folder/'soup_top3_bn.pt')
    return out
def read_rank(folder):
    rows=[]
    for p in (folder/'periodic').glob('epoch_*.pt'):
        d=torch.load(p,map_location='cpu',weights_only=False)
        rows.append({'epoch':int(d['epoch']),'path':f'periodic/{p.name}','raw_source_val_macro':float(d['raw_source_val_macro'])})
    return rows

def supervise_gates():
    formal={1:.840206,3:.829321}
    for ep in (50,100,150,200):
        paths=[OUT/f'progress_M{s}_{ep}.json' for s in (1,3)]
        while not all(p.exists() for p in paths):
            if ep==100 and (OUT/'epoch100_continue.json').exists(): break
            time.sleep(5)
        if not all(p.exists() for p in paths): break
        data=[json.loads(p.read_text()) for p in paths]
        pair={'epoch':ep,'seeds':data,'top3_soup_available':all(x['top3_soup_available'] for x in data),
              'stage149a_formal_source_macro':formal}
        if ep==100:
            m3=data[1]
            other=[m3.get('ema_best_gain_pt_vs_stage149a_formal'),m3.get('soup_gain_pt_vs_stage149a_formal')]
            raw=m3.get('raw_best_gain_pt_vs_stage149a_formal')
            no_nonraw_signal=all(x is not None and x<.20 for x in other)
            no_raw_signal=raw is not None and raw<.20
            pair['epoch100_early_stop_gate']={'all_nonraw_m3_gains_below_0_20pt':no_nonraw_signal,
                  'raw_m3_not_clearly_above_formal_below_0_20pt':no_raw_signal,
                  'decision':'HARD_STOP' if no_nonraw_signal and no_raw_signal else 'CONTINUE'}
            dump(OUT/'epoch100_continue.json',{'decision':pair['epoch100_early_stop_gate']['decision'],'reason':'source-only M3 gain gate','progress':pair['epoch100_early_stop_gate']})
        dump(OUT/f'progress_pair_{ep}.json',pair)
        print(json.dumps({'progress_pair_epoch':ep,'gate':pair.get('epoch100_early_stop_gate')},sort_keys=True),flush=True)
        if ep==100 and pair['epoch100_early_stop_gate']['decision']=='HARD_STOP': break
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('sanity','train','soup','eval-formal','supervisor'),required=True);ap.add_argument('--seed',type=int,choices=SEEDS,default=1);ap.add_argument('--gpu',type=int,default=0);ap.add_argument('--epochs',type=int,default=2);args=ap.parse_args()
    if args.mode=='sanity':
        rows=run_sanity(args.seed,args.gpu,args.epochs);write_csv(OUT/f'sanity_M{args.seed}.csv',rows);print(json.dumps(rows,indent=2))
    elif args.mode=='train': train_seed(args.seed,args.gpu,EPOCHS)
    elif args.mode=='eval-formal': print(json.dumps(evaluate_formal(args.seed,args.gpu),indent=2))
    elif args.mode=='supervisor': supervise_gates()
    else: print(json.dumps(make_soup(args.seed,args.gpu),indent=2))
if __name__=='__main__': main()
