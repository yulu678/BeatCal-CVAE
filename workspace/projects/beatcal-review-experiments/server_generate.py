"""Prior generation, calibration traces and diagnostics for saved review checkpoints."""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from review_runtime import install

def csv_write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def main(a):
    sys.path.insert(0,str(a.project_root.resolve()/'src'))
    from af_pinn_gen.models import ConditionalVAEPINN
    from af_pinn_gen.data.dataset import make_time_grid, AFWindowDataset
    from af_pinn_gen.data.signal_features import denormalize_conditions, normalize_conditions,extract_window_features
    from af_pinn_gen.losses import time_derivative
    install(a.variant)
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=checkpoint['config']
    ranges=cfg['data']['condition_ranges'];device=torch.device(a.device)
    model=ConditionalVAEPINN(cfg['model'],condition_ranges=ranges).to(device);model.load_state_dict(checkpoint['model']);model.eval()
    seed=int(cfg['seed']);rng=np.random.default_rng(seed+120000)
    # Each condition source is isolated and its selected indices are saved.
    source=Path(cfg['data']['root'])/'train/conditions.npy' if a.mode=='train' else a.project_root/'data/processed/afdb/external/conditions.npy'
    available=np.load(source,mmap_mode='r');idx=rng.choice(len(available),a.number,replace=len(available)<a.number)
    c=np.array(available[idx],dtype=np.float32)
    if a.mode=='non_grid':
        physical=denormalize_conditions(c,ranges);physical[:,2]=rng.uniform(3.1,9.1,a.number)
        c=normalize_conditions(physical,ranges)
    zm=rng.normal(size=(a.number,model.z_morph)).astype('float32');zr=rng.normal(size=(a.number,model.z_rhythm)).astype('float32')
    iid=rng.normal(size=(a.number,48)).astype('float32')
    fs=float(cfg['data']['target_fs']);length=round(fs*cfg['data']['duration_seconds'])
    a.output.mkdir(parents=True,exist_ok=True)
    archive=a.output/f'generated_{a.mode}.npz'
    fingerprint=dict(variant=a.variant,mode=a.mode,checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),seed=seed,number=a.number,
        condition_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    intent=a.output/f'generation_{a.mode}.intent.json'
    if intent.exists() and json.loads(intent.read_text(encoding='utf-8'))!=fingerprint:raise RuntimeError('Refusing mismatched generation resume')
    if archive.exists() and not intent.exists():raise FileExistsError(archive)
    intent.write_text(json.dumps(fingerprint,indent=2),encoding='utf-8')
    arrays={k:[] for k in ['signals','ventricular','fwaves','baseline','noise','beat_rr','beat_mask','beat_start_delay','instantaneous_frequency']}
    trace=[];model.generator.review_capture=True
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device);torch.cuda.synchronize(device)
    started=time.monotonic()
    with torch.no_grad():
        for start in range(0,a.number,a.batch_size):
            stop=min(a.number,start+a.batch_size);condition=torch.from_numpy(c[start:stop]).to(device)
            t=make_time_grid(length,fs,stop-start).to(device)
            model.generator.review_iid=torch.from_numpy(iid[start:stop]).to(device)
            out=model.sample(t,condition,torch.from_numpy(zm[start:stop]).to(device),torch.from_numpy(zr[start:stop]).to(device))
            mapping={'signals':'ecg','fwaves':'fwave'}
            for key in arrays:
                v=out[mapping.get(key,key)].detach().cpu().numpy()
                if key in ['signals','ventricular','fwaves','baseline','noise']:v=v[:,0]
                arrays[key].append(v)
            target=denormalize_conditions(c[start:stop],ranges)
            for stage,rr in enumerate(model.generator.review_trace):
                _,_,mask=model.generator._beatwise_phase_frequency(rr,t,(out['beat_start_delay']/out['beat_rr'][:,:1]))
                raw=rr.cpu().numpy();valid=mask.cpu().numpy()
                for j,r in enumerate(raw):
                    good=r[valid[j]];mu=good.mean() if len(good) else np.nan;cv=good.std()/mu if len(good) else np.nan
                    desired=60/target[j,0];bound=np.sqrt(max(0,(1/.35-desired)*(desired-.25)))/desired
                    trace.append(dict(window=start+j,stage=stage,n_complete=len(good),target_hr=float(target[j,0]),target_cv=float(target[j,1]),
                        measured_hr=60/mu if len(good) else np.nan,measured_cv=cv,hr_abs_error=abs(60/mu-target[j,0]) if len(good) else np.nan,
                        cv_abs_error=abs(cv-target[j,1]),necessary_variance_bound=bound,violates_necessary_bound=bool(target[j,1]>bound),
                        outside_interval_fraction=float(np.mean((good<.25)|(good>1/.35))) if len(good) else np.nan))
    if device.type=='cuda':torch.cuda.synchronize(device)
    elapsed=time.monotonic()-started
    temporary=a.output/f'generated_{a.mode}.partial.npz'
    np.savez_compressed(temporary,**{k:np.concatenate(v) for k,v in arrays.items()},conditions=c,
        conditions_physical=denormalize_conditions(c,ranges),z_morph=zm,z_rhythm=zr,fs=fs,
        amplitude_scale_mv=cfg['data'].get('amplitude_scale_mv',5.),seed=seed,variant=a.variant)
    temporary.replace(archive)
    csv_write(a.output/f'calibration_stages_{a.mode}.csv',trace)
    provenance=dict(**fingerprint,condition_source=str(source),condition_indices=idx.tolist(),
        generation_and_trace_seconds=elapsed,windows_per_second_including_trace=a.number/elapsed,
        parameter_count=sum(p.numel() for p in model.parameters()),
        peak_allocated_cuda_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else None,
        scope='IID uses same trained synthesizer but has no independently trained rhythm mapping' if a.variant=='iid_random' else 'prior generation from separately trained variant')
    (a.output/f'generation_{a.mode}.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    if a.diagnostics:
        # Functional latent exchange, finite conditions held fixed, same reference latents.
        rows=[];n=min(8,a.number)
        with torch.no_grad():
            for i in range(n):
                ci=torch.from_numpy(np.repeat(c[i:i+1],9,axis=0)).to(device);t=make_time_grid(length,fs,9).to(device)
                for change in ('morph','rhythm'):
                    m=np.repeat(zm[i:i+1],9,axis=0);r=np.repeat(zr[i:i+1],9,axis=0)
                    if change=='morph':m[1:]=rng.normal(size=m[1:].shape)
                    else:r[1:]=rng.normal(size=r[1:].shape)
                    out=model.sample(t,ci,torch.from_numpy(m).to(device),torch.from_numpy(r).to(device))
                    rr=out['beat_rr'].cpu().numpy();wave=out['ecg'][:,0].cpu().numpy()
                    for j in range(1,9):
                        f,_=extract_window_features(wave[j]*5,fs)
                        rows.append(dict(condition=i,changed_latent=change,draw=j,
                            max_internal_rr_difference_s=float(np.max(np.abs(rr[j]-rr[0]))),
                            waveform_rmse_normalized=float(np.sqrt(np.mean((wave[j]-wave[0])**2))),
                            detected_hr=f.mean_hr,detected_cv=f.rr_cv))
        csv_write(a.output/'latent_exchange.csv',rows)
        # Posterior diagnostics on held-out validation windows, not AFDB selection.
        data=AFWindowDataset(cfg['data']['root'],'val');mus=[];lvs=[];lossrows=[]
        for start in range(0,min(128,len(data)),a.batch_size):
            items=[data[j] for j in range(start,min(start+a.batch_size,128,len(data)))]
            batch={k:torch.stack([v[k] for v in items]).to(device) for k in items[0]}
            batch['time'].requires_grad_(True)
            out=model(batch['signal'],batch['time'],batch['condition'],deterministic=True)
            mus.append(torch.cat([out['morph_mu'],out['rhythm_mu']],1).detach().cpu().numpy())
            lvs.append(torch.cat([out['morph_logvar'],out['rhythm_logvar']],1).detach().cpu().numpy())
            terms={'phase_ode':F.smooth_l1_loss(time_derivative(out['phase'],batch['time'])/(2*np.pi),out['instantaneous_frequency']),
                'fwave_ode':F.smooth_l1_loss(time_derivative(out['fwave_phase'],batch['time'])/(2*np.pi),out['fwave_frequency'].sum(-1,keepdim=True)),
                'fwave_condition':F.smooth_l1_loss(out['fwave_frequency'].mean((1,2)),model.generator.decode_conditions(batch['condition'])[:,2])}
            params=[p for p in model.parameters() if p.requires_grad]
            for key,value in terms.items():
                gradients=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True) if value.requires_grad else []
                norm=np.sqrt(sum(float(g.detach().square().sum()) for g in gradients if g is not None))
                lossrows.append(dict(batch=start,term=key,value=float(value.detach()),parameter_gradient_l2=norm,requires_grad=bool(value.requires_grad)))
        mu,lv=np.concatenate(mus),np.concatenate(lvs);kl=.5*(mu**2+np.exp(lv)-1-lv)
        csv_write(a.output/'posterior_dimensions.csv',[dict(dimension=j,space='morph' if j<32 else 'rhythm',
            kl_mean=float(kl[:,j].mean()),posterior_mean_variance=float(mu[:,j].var()),mean=float(mu[:,j].mean()),
            variance=float((np.exp(lv[:,j])+mu[:,j]**2).mean()-mu[:,j].mean()**2)) for j in range(mu.shape[1])])
        csv_write(a.output/'consistency_gradients.csv',lossrows)
        (a.output/'diagnostic_protocol.json').write_text(json.dumps(dict(precision='float32',mode='eval',posterior='mean',
            split='val',maximum_windows=128,not_a_measurement_of_amp_training_gradients=True),indent=2),encoding='utf-8')
    (a.output/f'generation_{a.mode}.complete.json').write_text(json.dumps(dict(completed=True,**fingerprint),indent=2),encoding='utf-8')
    print('generated',archive,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--variant',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['matched','train','non_grid'],default='matched')
    p.add_argument('--number',type=int,default=2000);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--device',default='cuda');p.add_argument('--diagnostics',action='store_true')
    main(p.parse_args())
