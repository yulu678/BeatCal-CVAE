"""CPU evaluation of newly generated variants and saved external baselines."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys
from pathlib import Path

def main(a):
    root=a.project_root.resolve();runs=(root/a.runs).resolve();out=(root/a.output).resolve()
    for seed in a.seeds:
        for mode in a.modes:
            manifest=[dict(name='Real AFDB',path=str(root/'data/processed/afdb/external/signals.npy'),scale=5,fs=250)]
            for variant in a.variants:
                archive=runs/variant/f'seed_{seed}'/f'generated_{mode}.npz'
                if archive.exists():manifest.append(dict(name=variant,path=str(archive)))
            if mode=='matched':
                external={'AF-ECGSYN':'runs/comparison_baselines/ecgsyn','Conditional CVAE':'runs/paper_ablations/plain_cvae',
                    'Conditional WGAN-GP':'runs/comparison_baselines/wgan_gp','Pulse2Pulse':'runs/external_baselines/pulse2pulse_es200',
                    'SSSD-ECG':'runs/external_baselines/sssd_ecg'}
                for label,folder in external.items():
                    archive=root/folder/f'seed_{seed}/generated_afdb_matched.npz'
                    if archive.exists():manifest.append(dict(name=label,path=str(archive)))
            if len(manifest)==1:continue
            folder=out/mode/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
            intent=dict(manifest=manifest,seed=seed,maximum=a.maximum,delineation_windows=a.delineation_windows,
                audit_sha256=hashlib.sha256(Path(__file__).with_name('audit_waveforms.py').read_bytes()).hexdigest())
            ip=folder/'audit_intent.json'
            if ip.exists() and json.loads(ip.read_text(encoding='utf-8'))!=intent:
                raise RuntimeError(f'Refusing evaluation with changed protocol: {ip}; use a new --output directory')
            ip.write_text(json.dumps(intent,indent=2),encoding='utf-8')
            mp=folder/'manifest.json';mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            if not (folder/'completion.json').exists():
                with (folder/'audit.log').open('w',encoding='utf-8') as log:
                    subprocess.run([a.audit_python,'-u',str(Path(__file__).with_name('audit_waveforms.py')),'--manifest',str(mp),
                        '--project-root',str(root),'--output',str(folder),'--seed',str(seed),'--maximum',str(a.maximum),
                        '--delineation-windows',str(a.delineation_windows),'--workers',str(a.workers)],stdout=log,stderr=subprocess.STDOUT,check=True)
            with (folder/'postprocess.log').open('w',encoding='utf-8') as log:
                subprocess.run([a.audit_python,str(Path(__file__).with_name('analyze_local.py')),'--output',str(folder),'--frequency-only'],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            print('EVALUATED',folder,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,default=Path.cwd())
    p.add_argument('--runs',type=Path,default=Path('runs/beatcal_review_supplement_20261103'))
    p.add_argument('--output',type=Path,default=Path('runs/beatcal_review_supplement_20261103/evaluation'))
    p.add_argument('--audit-python',default=sys.executable);p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026])
    p.add_argument('--modes',nargs='+',default=['matched','train','non_grid'])
    p.add_argument('--variants',nargs='+',default=['full_legacy','full_beat_cv','fixed_only','learned_only','iid_random','no_dynamic'])
    p.add_argument('--maximum',type=int,default=2000);p.add_argument('--delineation-windows',type=int,default=250);p.add_argument('--workers',type=int,default=2)
    main(p.parse_args())
