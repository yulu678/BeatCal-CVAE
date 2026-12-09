"""Summary tables from real server outputs only; no placeholders as measurements."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy import stats

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def values(rows,key):
    a=np.array([float(r[key]) for r in rows if r.get(key) not in ('','nan',None)],float);return a[np.isfinite(a)]
def main(a):
    out=a.runs.resolve();stages=[]
    for path in out.glob('*/seed_*/calibration_stages_*.csv'):
        rows=read(path);variant=path.parent.parent.name;seed=int(path.parent.name[5:]);mode=path.stem[len('calibration_stages_'):]
        for stage in range(6):
            group=[r for r in rows if int(r['stage'])==stage]
            for hrlo,hrhi in ((0,999),(35,60),(60,90),(90,120),(120,160),(160,221)):
                for cvlo,cvhi in ((0,1),(0,.1),(.1,.2),(.2,.3),(.3,.61)):
                    subset=[r for r in group if hrlo<=float(r['target_hr'])<hrhi and cvlo<=float(r['target_cv'])<cvhi]
                    for metric in ('hr_abs_error','cv_abs_error'):
                        x=values(subset,metric)
                        achieved=sum(float(r['hr_abs_error'])<=5 and float(r['cv_abs_error'])<=.05 for r in subset)
                        stages.append(dict(variant=variant,seed=seed,mode=mode,stage=stage,hr_bin=f'{hrlo}-{hrhi}',cv_bin=f'{cvlo}-{cvhi}',
                            metric=metric,n=len(x),mean=float(x.mean()) if len(x) else np.nan,p95=float(np.quantile(x,.95)) if len(x) else np.nan,
                            maximum=float(x.max()) if len(x) else np.nan,n_all=len(subset),n_nonfinite=len(subset)-len(x),
                            hr5_cv005_joint_fraction=achieved/len(subset) if subset else np.nan,
                            necessary_bound_violations=sum(r['violates_necessary_bound']=='True' for r in subset)))
    write(out/'calibration_stage_summary.csv',stages)
    final=[]
    for path in (out/'evaluation').glob('*/seed_*/condition_errors_per_window.csv'):
        rows=read(path)
        for dataset in sorted({r['dataset'] for r in rows}):
            group=[r for r in rows if r['dataset']==dataset]
            for metric in ('hr_abs_error','cv_abs_error'):
                x=values(group,metric)
                final.append(dict(dataset=dataset,mode=path.parent.parent.name,seed=int(path.parent.name[5:]),metric=metric,n=len(x),
                    mean=x.mean() if len(x) else np.nan,p95=np.quantile(x,.95) if len(x) else np.nan,maximum=x.max() if len(x) else np.nan))
    write(out/'final_condition_summary.csv',final)
    # Aggregate each seed-level statistic, never pooled heartbeats as independent seeds.
    long=[]
    for path in (out/'evaluation').glob('*/seed_*/*.csv'):
        if path.name not in ('feature_distances.csv','coverage_sensitivity.csv'):continue
        mode=path.parent.parent.name;seed=int(path.parent.name[5:])
        for row in read(path):
            if path.name=='feature_distances.csv':
                keys=('dataset','domain','detector','upper_rr','metric');value=row.get('wasserstein')
            else:
                keys=('dataset','detector','upper_rr','policy','dimensions','minimum_rr');value=row.get('coverage')
            if value in ('',None,'nan'):continue
            long.append(dict(source=path.name,mode=mode,seed=seed,key=json.dumps({k:row.get(k,'') for k in keys},sort_keys=True),value=float(value)))
    write(out/'review_per_seed.csv',long)
    summary=[]
    for source,mode,key in sorted({(r['source'],r['mode'],r['key']) for r in long}):
        subset=[r for r in long if (r['source'],r['mode'],r['key'])==(source,mode,key)]
        if len({r['seed'] for r in subset})!=len(subset):raise ValueError('Duplicate seed')
        x=values(subset,'value');n=len(x);sd=x.std(ddof=1) if n>1 else np.nan;half=stats.t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
        summary.append(dict(source=source,mode=mode,**json.loads(key),n_seeds=n,mean=float(x.mean()),std=sd,ci95_low=x.mean()-half,ci95_high=x.mean()+half))
    write(out/'review_mean_ci95.csv',summary)
    print('SUMMARY',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);main(p.parse_args())
