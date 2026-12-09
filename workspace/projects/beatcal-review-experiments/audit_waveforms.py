"""CPU-only re-evaluation of saved ECGs; no model weights or training imports."""
from __future__ import annotations
import argparse, csv, hashlib, importlib.metadata, json, os, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import signal, stats
from scipy.spatial import cKDTree

FEATURES = ['hr', 'cv', 'sdnn_ms', 'rmssd_ms', 'sampen', 'pnn50', 'lag1']
LIMITS = (2.5, 1 / .35, 3.)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024**2), b''): h.update(b)
    return h.hexdigest()

def write_csv(path, rows):
    rows = list(rows)
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)

def finite(x):
    x = np.asarray(x, float); return x[np.isfinite(x)]

def describe(x):
    x = finite(x)
    return dict(n=len(x), mean=float(x.mean()) if len(x) else None,
                median=float(np.median(x)) if len(x) else None,
                p95=float(np.quantile(x, .95)) if len(x) else None,
                maximum=float(np.max(x)) if len(x) else None)

def dynamics(rr, upper):
    valid = np.isfinite(rr) & (rr >= .25) & (rr <= upper)
    r = rr[valid]; pairs = valid[:-1] & valid[1:]
    left, right = rr[:-1][pairs], rr[1:][pairs]; d = right-left
    mean = r.mean() if len(r) else np.nan
    lag = np.corrcoef(left, right)[0,1] if len(d)>1 and left.std()>1e-8 and right.std()>1e-8 else np.nan
    # Preserve temporal adjacency: never concatenate across rejected intervals.
    entropy = np.nan
    if len(r)>3 and r.std()>1e-8:
        counts = []
        for m in (2,3):
            windows = np.lib.stride_tricks.sliding_window_view(rr, m)
            usable = np.lib.stride_tricks.sliding_window_view(valid, m).all(1)
            a = windows[usable]
            count = sum(np.count_nonzero(np.max(np.abs(a[i+1:]-a[i]),axis=1) <= .2*r.std()) for i in range(len(a)))
            counts.append(count)
        if counts[0]: entropy = min(20., -np.log(max(counts[1],1e-12)/counts[0]))
    return dict(hr=60/mean if len(r) else np.nan, cv=r.std()/mean if len(r) else np.nan,
        sdnn_ms=1000*r.std() if len(r) else np.nan,
        rmssd_ms=1000*np.sqrt(np.mean(d*d)) if len(d) else np.nan,
        sampen=entropy, pnn50=np.mean(np.abs(d)>.05) if len(d) else np.nan, lag1=lag,
        n_rr=len(r), n_pairs=len(d), n_total_rr=len(rr), rejected=int((~valid).sum()))

def proxy(x, peaks, fs, before, after, bandpass):
    keep = np.ones(len(x), bool)
    for p in peaks: keep[max(0,p-round(before*fs)):min(len(x),p+round(after*fs)+1)] = False
    if keep.sum()<2: return None
    a = x.copy(); a[~keep]=np.interp(np.flatnonzero(~keep),np.flatnonzero(keep),a[keep])
    return bandpass(a,fs,3,12,order=4)

def spectrum(x, fs, seconds):
    f,p = signal.welch(x,fs=fs,nperseg=min(len(x),round(seconds*fs)))
    ok=(f>=3)&(f<=12); f,p=f[ok],p[ok]
    if not len(p) or p.sum()<=1e-20: return dict(peak_hz=np.nan,entropy=np.nan,width90_hz=np.nan,concentration=np.nan)
    q=p/p.sum(); peak=f[np.argmax(p)]; c=np.cumsum(q)
    return dict(peak_hz=float(peak),entropy=float(-np.sum(q*np.log(q+1e-20))/np.log(len(q))),
        width90_hz=float(np.interp(.95,c,f)-np.interp(.05,c,f)),
        concentration=float(q[np.abs(f-peak)<=.25+1e-10].sum()))

def worker(item):
    name,index,x,fs,delineate,project = item
    sys.path.insert(0,str(Path(project)/'src'))
    from af_pinn_gen.data.signal_features import detect_r_peaks, bandpass
    import neurokit2 as nk
    warnings.filterwarnings('ignore')
    x=np.asarray(x,np.float64)
    if not np.all(np.isfinite(x)):
        return dict(name=name,index=index,invalid_signal=True,rhythm=[],spectra=[],beats=[],errors=['nonfinite_signal'])
    original=detect_r_peaks(x,fs)
    detectors={'original':original}; errors=[]
    try:
        clean=nk.ecg_clean(x,sampling_rate=fs,method='neurokit')
        _,info=nk.ecg_peaks(clean,sampling_rate=fs,method='neurokit',correct_artifacts=False)
        detectors['neurokit']=np.asarray(info['ECG_R_Peaks'],int)
    except Exception as e: errors.append('alternative_detector:'+str(e))
    rhythm=[]
    for method,peaks in detectors.items():
        rr=np.diff(peaks)/fs
        for upper in LIMITS: rhythm.append(dict(dataset=name,window=index,detector=method,upper_rr=upper,**dynamics(rr,upper)))
    spectra=[]
    for label,b,a in [('standard',.08,.12),('wide',.12,.20)]:
        residual=proxy(x,original,fs,b,a,bandpass)
        if residual is None:
            errors.append('atrial_proxy_no_unmasked_samples:'+label); continue
        for seconds in (2,4,8):
            spectra.append(dict(dataset=name,window=index,suppression=label,welch_seconds=seconds,**spectrum(residual,fs,seconds)))
        segment=[spectrum(part,fs,2)['peak_hz'] for part in np.array_split(residual,5)]
        spectra[-2]['segment_peak_std_hz']=float(np.std(segment))
    beats=[]
    if delineate:
        try:
            # Same supplied R detector, cleaning and DWT configuration for every group.
            clean=nk.ecg_clean(x,sampling_rate=fs,method='neurokit')
            _,w=nk.ecg_delineate(clean,rpeaks=original,sampling_rate=fs,method='dwt',show=False,check=False)
            if any(len(w[k])!=len(original) for k in ['ECG_R_Onsets','ECG_R_Offsets','ECG_T_Offsets','ECG_T_Peaks']):
                raise ValueError('delineator_length_mismatch')
            for j,r in enumerate(original):
                onset,offset,tend,tp=[float(w[k][j]) for k in ['ECG_R_Onsets','ECG_R_Offsets','ECG_T_Offsets','ECG_T_Peaks']]
                good=np.isfinite(onset+offset) and onset<=r<=offset and onset<offset
                baseline=np.median(clean[max(0,r-round(.2*fs)):max(1,r-round(.1*fs))])
                area=np.trapezoid(np.abs(clean[int(onset):int(offset)+1]-baseline),dx=1/fs) if good else np.nan
                beats.append(dict(dataset=name,window=index,beat=j,r_sample=int(r),
                    prev_rr_s=(r-original[j-1])/fs if j else np.nan,
                    next_rr_s=(original[j+1]-r)/fs if j+1<len(original) else np.nan,
                    qrs_ms=(offset-onset)/fs*1000 if good else np.nan,
                    qt_ms=(tend-onset)/fs*1000 if good and np.isfinite(tend) and offset<tend else np.nan,
                    qrs_area_mv_s=area,r_amplitude_mv=float(clean[r]-baseline),
                    t_amplitude_mv=float(clean[int(tp)]-baseline) if np.isfinite(tp) and 0<=tp<len(clean) else np.nan,
                    t_latency_ms=(tp-r)/fs*1000 if np.isfinite(tp) and tp>r else np.nan))
        except Exception as e: errors.append('delineator:'+str(e))
    return dict(name=name,index=index,invalid_signal=False,rhythm=rhythm,spectra=spectra,beats=beats,
                detected_peaks=len(original),delineate=delineate,errors=errors)

def coverage(real, generated, columns, policy, minimum):
    a=np.array([[r[k] for k in columns] for r in real if r['n_rr']>=minimum],float).reshape(-1,len(columns))
    b=np.array([[r[k] for k in columns] for r in generated if r['n_rr']>=minimum],float).reshape(-1,len(columns))
    before=(len(a),len(b))
    if policy=='complete': a=a[np.isfinite(a).all(1)]; b=b[np.isfinite(b).all(1)]
    else:
        if not len(a): return dict(n_real=0,n_generated=len(b),coverage=np.nan,density=np.nan)
        med=np.array([np.median(finite(a[:,j])) if len(finite(a[:,j])) else 0 for j in range(a.shape[1])])
        a=np.where(np.isfinite(a),a,med); b=np.where(np.isfinite(b),b,med)
    if len(a)<6 or not len(b): return dict(n_real=len(a),n_generated=len(b),coverage=np.nan,density=np.nan)
    mu=a.mean(0); scale=a.std(0); scale[scale<1e-12]=1
    a=(a-mu)/scale; b=(b-mu)/scale
    tree=cKDTree(a); radii=tree.query(a,k=6)[0][:,-1]
    gen=cKDTree(b); closest=gen.query(a,k=1)[0]
    count=gen.query_ball_point(a,radii,return_length=True)
    return dict(n_real=len(a),n_generated=len(b),n_real_before=before[0],n_generated_before=before[1],
                coverage=float(np.mean(closest<=radii)),density=float(count.sum()/(5*len(b))))

def aggregate(output, records, delineation_n):
    rhythm=[r for w in records for r in w['rhythm']]; spectra=[r for w in records for r in w['spectra']]
    beats=[r for w in records for r in w['beats']]
    write_csv(output/'rhythm_per_window.csv',rhythm); write_csv(output/'atrial_spectra_per_window.csv',spectra)
    write_csv(output/'morphology_per_beat.csv',beats)
    write_csv(output/'failures.csv',[dict(dataset=w['name'],window=w['index'],error=e) for w in records for e in w['errors']])
    names=sorted({w['name'] for w in records}); cov=[]; distributions=[]; validity=[]; coupling=[]
    for name in names:
        windows=[w for w in records if w['name']==name]
        group=[r for r in beats if r['dataset']==name]
        validity.append(dict(dataset=name,windows=len(windows),nonfinite_windows=sum(w['invalid_signal'] for w in windows),
            delineation_requested=sum(w.get('delineate',False) for w in windows),
            delineation_failed=sum(any(e.startswith('delineator:') for e in w['errors']) for w in windows),
            detected_beats_in_delineated_windows=sum(w.get('detected_peaks',0) for w in windows if w.get('delineate')),
            valid_qrs=sum(np.isfinite(r['qrs_ms']) for r in group),valid_qt=sum(np.isfinite(r['qt_ms']) for r in group)))
        for upper in LIMITS:
            for detector in ('original','neurokit'):
                ref=[r for r in rhythm if r['dataset']=='Real AFDB' and r['detector']==detector and r['upper_rr']==upper]
                gen=[r for r in rhythm if r['dataset']==name and r['detector']==detector and r['upper_rr']==upper]
                total=sum(r['n_total_rr'] for r in gen); rejected=sum(r['rejected'] for r in gen)
                validity.append(dict(dataset=name,detector=detector,upper_rr=upper,n_total_rr=total,
                    rejected_rr=rejected,rejected_fraction=rejected/total if total else np.nan,
                    valid_feature_windows=sum(all(np.isfinite(r[k]) for k in FEATURES) for r in gen),
                    no_valid_rr_windows=sum(r['n_rr']==0 for r in gen)))
                for policy in ('impute','complete'):
                    for exclude_entropy in (False,True):
                        cols=[k for k in FEATURES if not(exclude_entropy and k=='sampen')]
                        for minimum in (0,5,10,15):
                            cov.append(dict(dataset=name,detector=detector,upper_rr=upper,policy=policy,
                                dimensions=len(cols),minimum_rr=minimum,**coverage(ref,gen,cols,policy,minimum)))
                for k in FEATURES:
                    a,b=finite([r[k] for r in ref]),finite([r[k] for r in gen])
                    distributions.append(dict(domain='rhythm',dataset=name,detector=detector,upper_rr=upper,metric=k,
                        wasserstein=float(stats.wasserstein_distance(a,b)) if len(a) and len(b) else np.nan,
                        n_real=len(a),n_generated=len(b)))
        for domain,rows,keys in [('morphology',beats,['qrs_ms','qt_ms','qrs_area_mv_s','r_amplitude_mv','t_amplitude_mv','t_latency_ms']),
                                ('atrial_proxy',spectra,['entropy','width90_hz','concentration','segment_peak_std_hz'])]:
            for k in keys:
                filt=lambda r:r['dataset']=='Real AFDB' if domain=='morphology' else r['dataset']=='Real AFDB' and r['suppression']=='standard' and r['welch_seconds']==4
                a=finite([r.get(k,np.nan) for r in rows if filt(r)])
                b=finite([r.get(k,np.nan) for r in rows if r['dataset']==name and (domain=='morphology' or r['suppression']=='standard' and r['welch_seconds']==4)])
                distributions.append(dict(domain=domain,dataset=name,metric=k,n_real=len(a),n_generated=len(b),
                    real_mean=float(a.mean()) if len(a) else np.nan,generated_mean=float(b.mean()) if len(b) else np.nan,
                    wasserstein=float(stats.wasserstein_distance(a,b)) if len(a) and len(b) else np.nan))
        for rrkey in ('prev_rr_s','next_rr_s'):
            selected=[r for r in group if np.isfinite(r[rrkey]) and np.isfinite(r['qrs_ms'])]
            correlation=stats.spearmanr([r[rrkey] for r in selected],[r['qrs_ms'] for r in selected]).statistic if len(selected)>2 else np.nan
            coupling.append(dict(dataset=name,rr=rrkey,bin='all',n_beats=len(selected),spearman=correlation,
                interpretation='descriptive pooled beats; not independent model replicates'))
            for low,high in ((.25,.5),(.5,.75),(.75,1),(1,1.5),(1.5,3)):
                values=[r['qrs_ms'] for r in selected if low<=r[rrkey]<high]
                coupling.append(dict(dataset=name,rr=rrkey,bin=f'{low}-{high}',**describe(values)))
    write_csv(output/'coverage_sensitivity.csv',cov); write_csv(output/'feature_distances.csv',distributions)
    write_csv(output/'measurement_validity.csv',validity);write_csv(output/'qrs_rr_coupling.csv',coupling)

def run(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    protocol=dict(seed=args.seed,maximum=args.maximum,delineation_windows=args.delineation_windows,
        detectors=['original','neurokit'],limits=list(LIMITS),features=FEATURES,
        entropy='undefined or unavailable => NaN; no adjacency bridging; zero matches capped at 20',
        morphology='uniform prespecified subset, same DWT; no physiologic normal-range trimming',
        inference='single generator seed descriptive re-evaluation, no between-seed confidence interval',
        versions={k:importlib.metadata.version(k) for k in ['numpy','scipy','neurokit2']},
        code_sha256=sha(__file__),inputs=[])
    items=[]; rng=np.random.default_rng(args.seed)
    for source in manifest:
        path=Path(source['path']); scale=float(source.get('scale',5));fs=float(source.get('fs',250))
        if path.suffix=='.npy': a=np.load(path,mmap_mode='r');indices=rng.choice(len(a),min(len(a),args.maximum),replace=False)
        else:
            with np.load(path,allow_pickle=False) as z:
                a=np.array(z['signals']);scale=float(z['amplitude_scale_mv']);fs=float(z['fs'])
            indices=np.arange(min(len(a),args.maximum))
        morph=set(np.random.default_rng(args.seed+997).choice(len(indices),min(args.delineation_windows,len(indices)),replace=False).tolist())
        protocol['inputs'].append({**source,'sha256':sha(path),'indices':indices.tolist(),'delineated_positions':sorted(morph),'fs':fs,'scale':scale})
        for i,idx in enumerate(indices):items.append((source['name'],int(idx),np.asarray(a[idx]).reshape(-1)*scale,fs,i in morph,str(args.project_root.resolve())))
    (output/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    records=[]; started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,result in enumerate(pool.map(worker,items,chunksize=10)):
            records.append(result)
            if (i+1)%100==0: print(f'{i+1}/{len(items)} windows, elapsed {time.monotonic()-started:.1f}s',flush=True)
    aggregate(output,records,args.delineation_windows)
    (output/'completion.json').write_text(json.dumps(dict(completed=True,windows=len(items),seconds=time.monotonic()-started,
        scope='saved waveforms only; no training; no expert ground truth'),indent=2),encoding='utf-8')
    print('COMPLETE',output,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--maximum',type=int,default=2000)
    p.add_argument('--delineation-windows',type=int,default=250);p.add_argument('--seed',type=int,default=42);p.add_argument('--workers',type=int,default=2)
    run(p.parse_args())
