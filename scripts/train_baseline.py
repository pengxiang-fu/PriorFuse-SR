"""Train VDSR/SwinIR at x2 or x4 under the manuscript protocol."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from cpnet.classic_baseline import VDSR
from cpnet.swinir import build_swinir,source_paths
from cpnet.data import IXISlices,StepSampler
from cpnet.io import atomic_json,save_checkpoint,sha256,source_hashes
from scripts.classic_baseline import configure,evaluate
from scripts.train import make_scheduler


def loader_iterator_restoring_rng(loader, resumed):
    """Resume must not consume an extra main-process RNG draw for worker seeding."""
    before=torch.get_rng_state() if resumed else None
    it=iter(loader)
    if resumed:
        torch.set_rng_state(before)
    return it


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',required=True,choices=['vdsr','swinir'])
    p.add_argument('--scale',type=int,choices=[2,4],required=True)
    p.add_argument('--run',required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--device',default='cuda')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    refs=json.loads((root/'configs/baseline_references.json').read_text())
    cfg=copy.deepcopy(refs[a.method]['config'])
    if a.method=='swinir':
        cfg['acquisition_scale']=a.scale
        cfg['name']=f'SwinIR-grayscale-same-grid-MRI-x{a.scale}-10k'
        cfg['upstream']['MRI_adaptation']=f'Same-grid restoration branch, Fourier acquisition x{a.scale}; no native-LR pixelshuffle'
        tc=cfg['training']
    else:
        cfg['scale']=a.scale
        tc=cfg
    tc['steps']=a.steps
    data_cfg=refs['cpnet_full']['config']['data']
    device=torch.device(a.device)
    configure(cfg['seed'],device)
    manifest=root/data_cfg['manifest']
    hashes=source_hashes(root)
    if a.method=='swinir':
        hashes.update({str(x.relative_to(root)):sha256(x) for x in source_paths().values()})
    manifest_hash=sha256(manifest)
    model=(VDSR() if a.method=='vdsr' else build_swinir(cfg['model'])).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=tc['lr'],betas=tuple(tc['betas']))
    scheduler=make_scheduler(optimizer,tc)
    dest=Path(a.run);dest.mkdir(parents=True,exist_ok=True)
    start=0
    if (dest/'last.pt').exists():
        if not a.resume:
            raise FileExistsError('Use explicit --resume')
        state=torch.load(dest/'last.pt',map_location='cpu',weights_only=False)
        if state['config']!=cfg or state['manifest_sha256']!=manifest_hash or state['source_hashes']!=hashes:
            raise RuntimeError('Resume source/data/config mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        start=state['step']
    elif a.resume:
        raise FileNotFoundError('No checkpoint for requested resume')
    metadata={'method':a.method,'scale':a.scale,'steps':a.steps,'config':cfg,'manifest_sha256':manifest_hash,
              'source_hashes':hashes,'reference_x4':refs[a.method]['checkpoint'],
              'parameters':sum(p.numel() for p in model.parameters()),'job_id':os.environ.get('SLURM_JOB_ID'),
              'device':str(device),'schedule_note':'Preserves each method archived x4 LR schedule; VDSR does not use the CPNet 5k/7.5k/9k decay',
              'diagnostic':a.steps!=10000}
    atomic_json(dest/'metadata.json',metadata)
    data=IXISlices(manifest,'train',a.scale,data_cfg['patch'],data_cfg['augment'],cfg['seed'],inverse=data_cfg['inverse'])
    val=IXISlices(manifest,'val',a.scale,inverse=data_cfg['inverse'])
    sampler=StepSampler(len(data),4,a.steps,start,cfg['seed'])
    loader=DataLoader(data,batch_size=4,sampler=sampler,num_workers=a.workers,
                      pin_memory=device.type=='cuda',persistent_workers=a.workers>0)
    it=loader_iterator_restoring_rng(loader,bool(a.resume))
    t0=time.monotonic();model.train()
    with open(dest/'train.jsonl','a',buffering=1) as log:
        for step,batch in enumerate(it,start+1):
            optimizer.zero_grad(set_to_none=True)
            prediction=model(batch['lr'].to(device))
            loss=F.l1_loss(prediction,batch['hr'].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite baseline loss')
            loss.backward()
            if step==start+1:
                grad={n:float(p.grad.abs().sum()) for n,p in model.named_parameters() if p.grad is not None}
                if not grad or not all(np.isfinite(x) for x in grad.values()) or sum(grad.values())<=0:
                    raise RuntimeError('Dead/nonfinite gradient')
                atomic_json(dest/'gradient_gate.json',grad)
            torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
            optimizer.step();scheduler.step()
            row={'step':step,'l1':float(loss.detach()),'lr_next':scheduler.get_last_lr()[0],
                 'seconds':time.monotonic()-t0}
            log.write(json.dumps(row)+'\n')
            if step==start+1 or step%50==0:
                print(a.method,json.dumps(row),flush=True)
            if step%500==0 or step==a.steps:
                state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                       'step':step,'scale':a.scale,'config':cfg,'manifest_sha256':manifest_hash,'source_hashes':hashes,
                       'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}
                save_checkpoint(dest/'last.pt',state)
                atomic_json(dest/'summary.json',{'step':step,'complete':step==a.steps,'target_steps':a.steps,
                                                'scale':a.scale,'diagnostic':a.steps!=10000,'last':row})
    if not (dest/'validation_010000/report.json').exists():
        if a.steps!=10000:
            return
        target=dest/'validation_010000'
        if target.exists():
            import shutil
            shutil.rmtree(target)  # interrupted metrics only; checkpoint is preserved
        report=evaluate(model,val,device,dest/'validation_010000')
        print(a.method,f'X{a.scale}_VALIDATION',json.dumps(report['means']),flush=True)


if __name__=='__main__':
    main()
