"""Mechanism checks; synthetic inputs are not manuscript experiments."""
import argparse,sys,unittest
from pathlib import Path
import numpy as np
import torch
import yaml
p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,default=Path.cwd())
args,rest=p.parse_known_args()
ROOT=args.project_root.resolve()
sys.path.insert(0,str(ROOT/'src'))
from af_pinn_gen.models import ConditionalVAEPINN
from af_pinn_gen.models.generator import AFPhysicsGenerator
from af_pinn_gen.data.dataset import make_time_grid
from af_pinn_gen.losses import LossComputer
from review_runtime import install,beat_condition
from audit_waveforms import dynamics,coverage,FEATURES
import af_pinn_gen.train as train

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(42)
        self.original=AFPhysicsGenerator._beatwise_rhythm
        self.cfg=yaml.safe_load(Path(__file__).with_name('base_config.yaml').read_text())
        self.model=ConditionalVAEPINN(self.cfg['model'],self.cfg['data']['condition_ranges']).eval()
        self.t=make_time_grid(500,50,2);self.c=torch.tensor([[.3,.4,.2,.2,.1],[.5,.3,.5,.2,.1]])
        self.zm=torch.randn(2,32);self.zr=torch.randn(2,16,requires_grad=True)
    def tearDown(self):
        AFPhysicsGenerator._beatwise_rhythm=self.original;train.LossComputer=LossComputer
    def test_full_forward_identical(self):
        a=self.model.sample(self.t,self.c,self.zm,self.zr)
        install('full_legacy');b=self.model.sample(self.t,self.c,self.zm,self.zr)
        for key in ('ecg','phase','beat_rr','beat_mask','beat_start_delay'):
            self.assertTrue(torch.equal(a[key],b[key]),key)
    def test_fixed_only_bypasses_learning_head(self):
        install('fixed_only');out=self.model.sample(self.t,self.c,self.zm,self.zr)
        out['beat_rr'].square().sum().backward()
        self.assertIsNone(self.model.generator.beat_innovation_head.weight.grad)
        self.assertTrue(torch.isfinite(self.zr.grad).all())
    def test_learned_only_ignores_fixed_projection(self):
        install('learned_only');a=self.model.sample(self.t,self.c,self.zm,self.zr)['beat_rr']
        with torch.no_grad():self.model.generator.beat_noise_projection.fill_(100)
        b=self.model.sample(self.t,self.c,self.zm,self.zr)['beat_rr']
        self.assertTrue(torch.equal(a,b))
    def test_beat_condition_definition_and_gradient(self):
        class Generator:
            def decode_conditions(self,c):return torch.tensor([[60.,.5,6.,1.,.1]])
        rr=torch.tensor([[.5,1.5,9.]],requires_grad=True)
        value=beat_condition({'beat_rr':rr,'beat_mask':torch.tensor([[True,True,False]])},None,Generator())
        self.assertLess(float(value.detach()),1e-12);value.backward()
        self.assertEqual(float(rr.grad[0,2]),0);self.assertTrue(torch.isfinite(rr.grad).all())
        time=np.repeat([.5,1.5],[50,150]);self.assertAlmostEqual(time.std()/time.mean(),.3464101615,places=8)
    def test_invalid_intervals_never_bridge(self):
        d=dynamics(np.array([.5,3.,.7]),2.5)
        self.assertEqual(d['n_pairs'],0);self.assertTrue(np.isnan(d['rmssd_ms']))
    def test_no_cropped_members_in_cv(self):
        class Generator:
            def decode_conditions(self,c):return torch.tensor([[60.,.5,6.,1.,.1]])
        a=beat_condition({'beat_rr':torch.tensor([[.5,1.5,4.]]),'beat_mask':torch.tensor([[1,1,0]])},None,Generator())
        b=beat_condition({'beat_rr':torch.tensor([[.5,1.5,99.]]),'beat_mask':torch.tensor([[1,1,0]])},None,Generator())
        self.assertEqual(a,b)
    def test_identity_coverage(self):
        rng=np.random.default_rng(1)
        rows=[dict(n_rr=10,**dict(zip(FEATURES,v))) for v in rng.normal(size=(20,7))]
        result=coverage(rows,rows,FEATURES,'complete',5)
        self.assertEqual(result['coverage'],1.)

if __name__=='__main__':unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
