"""Isolated training/controller; run inside the user's existing af_pinn environment."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import yaml
VARIANTS=('full_legacy','full_beat_cv','fixed_only','learned_only','no_dynamic')

HERE=Path(__file__).resolve().parent

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def launch(command,log,root):
    print('COMMAND',subprocess.list2cmdline(list(map(str,command))),flush=True)
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as f:
        f.write('\nCOMMAND '+subprocess.list2cmdline(list(map(str,command)))+'\n');f.flush()
        subprocess.run(list(map(str,command)),cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)

def preflight(a):
    root=a.project_root.resolve()
    if root==a.output.resolve():raise ValueError('Output must be a new run directory, not project root')
    free=shutil.disk_usage(root).free/2**30
    if free<10:raise RuntimeError(f'Insufficient free disk: {free:.2f} GiB')
    for seed in a.seeds:
        init=root/'runs/paper_ablations/full'/f'seed_{seed}/best.pt'
        if not init.exists():raise FileNotFoundError(f'Matched initialization required: {init}')
    template=yaml.safe_load((HERE/'base_config.yaml').read_text(encoding='utf-8'))
    for split in ('train','val'):
        folder=root/template['data']['root']/split
        for name in ('signals.npy','conditions.npy','fwaves.npy','rhythm_targets_v2.npy','rhythm_target_names_v2.npy'):
            if not (folder/name).exists():raise FileNotFoundError(folder/name)
    if a.stage!='prepare':
        if a.device!='cuda':raise ValueError('Formal server protocol is cuda; no silent CPU fallback')
        chosen=os.environ.get('CUDA_VISIBLE_DEVICES','')
        if not chosen or ',' in chosen:raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly one free GPU')
        for args in (['-L'],[],['--query-gpu=index,name,memory.free,memory.total,utilization.gpu','--format=csv'],
                     ['--query-compute-apps=pid,process_name,used_memory','--format=csv']):
            subprocess.run(['nvidia-smi',*args],check=True)
        memory=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
        if not chosen.isdigit():raise RuntimeError('This runner requires a numeric physical GPU index')
        if int(chosen)>=len(memory) or float(memory[int(chosen)])<4096:raise RuntimeError('Reserve at least 4 GiB free GPU memory; estimate 1-3 GiB for the original batch-16 model')
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in active af_pinn; not falling back to CPU')
        print('PREFLIGHT GREEN',json.dumps(dict(python=sys.executable,cuda_visible_devices=chosen,
            torch=torch.__version__,free_disk_gib=free,estimated_vram_gib='1-3',output=str(a.output.resolve()))),flush=True)
    return template

def main(a):
    root=a.project_root.resolve();os.chdir(root);a.output=a.output.resolve()
    template=preflight(a);a.output.mkdir(parents=True,exist_ok=True)
    if a.stage=='preflight':return
    data_hashes={str(p.relative_to(root)):sha(p) for split in ('train','val') for p in (root/template['data']['root']/split).glob('*.npy')}
    for seed in a.seeds:
        init=root/'runs/paper_ablations/full'/f'seed_{seed}/best.pt'
        for variant in a.variants:
            folder=a.output/variant/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
            cfg=json.loads(json.dumps(template));cfg['seed']=seed;cfg['output_dir']=str(folder)
            cfg['experiment_name']=variant;cfg['data']['root']=str(root/cfg['data']['root'])
            cfg['train']['epochs']=a.epochs
            if variant=='no_dynamic':
                for k in ('rhythm_rmssd','rhythm_pnn50','rhythm_lag1','rhythm_delta_std'):cfg['loss'][k]=0
            cfg['review']=dict(variant=variant,loss_definition='beat_uniform' if variant=='full_beat_cv' else 'historical_time_grid')
            hashes={str(p.relative_to(root)):sha(p) for p in [root/'src/af_pinn_gen/models/generator.py',root/'src/af_pinn_gen/losses.py',root/'src/af_pinn_gen/train.py']}
            hashes.update({p.name:sha(p) for p in [HERE/'review_runtime.py',HERE/'train_entry.py',HERE/'server_generate.py',HERE/'base_config.yaml']})
            manifest=dict(variant=variant,seed=seed,initialization_sha256=sha(init),code_sha256=hashes,config=cfg,
                data_manifest_sha256=sha(root/template['data']['root']/'manifest.json'),data_sha256=data_hashes)
            path=folder/'review_manifest.json'
            if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=manifest:raise RuntimeError(f'Refusing mismatched resume: {path}')
            path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            config=folder/'review_config.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
            if a.stage=='prepare':continue
            if a.stage in ('train','all') and not (folder/'training_complete.json').exists():
                command=[sys.executable,'-u',HERE/'train_entry.py','--project-root',root,'--variant',variant,'--config',config,'--device',a.device]
                command+=['--resume',folder/'latest.pt'] if (folder/'latest.pt').exists() else ['--init-from',init]
                start=time.monotonic();launch(command,folder/'train.log',root)
                (folder/'runtime.json').write_text(json.dumps(dict(wall_seconds_this_invocation=time.monotonic()-start,
                    note='resume time excludes previous invocations'),indent=2),encoding='utf-8')
            if a.stage in ('generate','all'):
                checkpoint=folder/'best.pt'
                if not checkpoint.exists():raise FileNotFoundError(checkpoint)
                for mode in (('matched','train','non_grid') if variant in ('full_legacy','full_beat_cv') else ('matched',)):
                    if (folder/f'generation_{mode}.complete.json').exists():continue
                    command=[sys.executable,'-u',HERE/'server_generate.py','--project-root',root,'--checkpoint',checkpoint,
                        '--variant',variant,'--output',folder,'--mode',mode,'--number',a.number,'--batch-size',a.batch_size,'--device',a.device]
                    if mode=='matched' and variant in ('full_legacy','full_beat_cv'):command+=['--diagnostics']
                    launch(command,folder/f'generate_{mode}.log',root)
                if variant=='full_legacy':
                    random_dir=a.output/'iid_random'/f'seed_{seed}'
                    if not (random_dir/'generation_matched.complete.json').exists():
                        launch([sys.executable,'-u',HERE/'server_generate.py','--project-root',root,'--checkpoint',checkpoint,
                            '--variant','iid_random','--output',random_dir,'--number',a.number,'--batch-size',a.batch_size,'--device',a.device],random_dir/'generate.log',root)
    print('STAGE COMPLETE',a.stage,a.output,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,default=Path.cwd())
    p.add_argument('--output',type=Path,default=Path('runs/beatcal_review_supplement_20261103'))
    p.add_argument('--stage',choices=['prepare','preflight','train','generate','all'],default='preflight')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026]);p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS[:4]))
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--number',type=int,default=2000);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--device',default='cuda')
    main(p.parse_args())
