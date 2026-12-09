"""Synthetic CPU end-to-end wiring check. Never use its outputs as research results."""
import argparse,json,os,subprocess,sys
from pathlib import Path
import numpy as np
import yaml

def main(a):
    root=a.project_root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42);cfg=yaml.safe_load(Path(__file__).with_name('base_config.yaml').read_text())
    data=out/'synthetic_data';data.mkdir(exist_ok=True)
    (data/'manifest.json').write_text(json.dumps(dict(target_fs=50)),encoding='utf-8')
    names=['rmssd_ms','pnn50','rr_lag1','delta_rr_std_ms','num_valid_rr','num_valid_pairs','rr_lag1_valid']
    for split,n in [('train',4),('val',2)]:
        folder=data/split;folder.mkdir(exist_ok=True)
        np.save(folder/'signals.npy',rng.normal(0,.05,(n,500)).astype('float32'))
        np.save(folder/'fwaves.npy',np.zeros((n,500),'float32'))
        np.save(folder/'conditions.npy',np.tile(np.array([.3,.3,.3,.2,.1],'float32'),(n,1)))
        np.save(folder/'rhythm_targets_v2.npy',np.tile(np.array([100,.5,.1,100,10,9,1],'float32'),(n,1)))
        np.save(folder/'rhythm_target_names_v2.npy',np.array(names))
    cfg['data'].update(root=str(data),target_fs=50)
    cfg['train'].update(epochs=1,batch_size=2,amp=False,selection_start_epoch=0)
    for variant in ('full_legacy','full_beat_cv'):
        folder=out/variant;folder.mkdir(exist_ok=True);cfg['output_dir']=str(folder);cfg['review']=dict(variant=variant)
        path=folder/'smoke_config.yaml';path.write_text(yaml.safe_dump(cfg),encoding='utf-8')
        cmd=[sys.executable,str(Path(__file__).with_name('train_entry.py')),'--project-root',str(root),'--variant',variant,
            '--config',str(path),'--device','cpu']
        with (folder/'smoke.log').open('w',encoding='utf-8') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        cmd=[sys.executable,str(Path(__file__).with_name('server_generate.py')),'--project-root',str(root),'--variant',variant,
            '--checkpoint',str(folder/'best.pt'),'--output',str(folder/'generation'),'--mode','train','--number','2','--batch-size','2','--device','cpu']
        with (folder/'generation_smoke.log').open('w',encoding='utf-8') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('PASS synthetic training/generation:',variant,flush=True)
    (out/'NOT_FOR_PAPER.json').write_text(json.dumps(dict(synthetic=True,real_training=False)),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
