"""Process-local extensions: originals stay unmodified; use this loader at inference."""
from __future__ import annotations
import math
import torch
from torch.nn import functional as F

VARIANTS=('full_legacy','full_beat_cv','fixed_only','learned_only','no_dynamic')

def beat_condition(output, condition, generator):
    rr=output['beat_rr']; mask=output['beat_mask'].to(rr.dtype)
    count=mask.sum(1); mean=(rr*mask).sum(1)/count.clamp_min(1)
    variance=((rr-mean[:,None]).square()*mask).sum(1)/count.clamp_min(1)
    cv=torch.sqrt(variance+1e-8)/mean.clamp_min(1e-4)
    target=generator.decode_conditions(condition)
    zero=rr.sum()*0
    hr=F.smooth_l1_loss(mean[count>0].reciprocal(),target[count>0,0]/60) if (count>0).any() else zero
    dispersion=F.smooth_l1_loss(cv[count>1],target[count>1,1]) if (count>1).any() else zero
    return hr+dispersion

def install(variant):
    if variant not in (*VARIANTS,'iid_random'): raise ValueError(variant)
    from af_pinn_gen.models.generator import AFPhysicsGenerator
    from af_pinn_gen.losses import LossComputer
    import af_pinn_gen.train as train
    original=AFPhysicsGenerator._beatwise_rhythm
    if getattr(original,'_review_hook',False): raise RuntimeError('Hooks already installed in this process')

    def rhythm(self,z,condition,time,base_hz,target_cv,start_fraction=None):
        learned=self.beat_innovation_head(self.beat_context(torch.cat([z,condition],-1))) if variant!='fixed_only' and variant!='iid_random' else z.new_zeros(z.shape[0],self.max_rhythm_beats)
        prior=z@self.beat_noise_projection if variant!='learned_only' else torch.zeros_like(learned)
        innovations=learned+prior
        if variant=='iid_random':
            if not hasattr(self,'review_iid'): raise RuntimeError('Precomputed per-window IID innovations required')
            innovations=self.review_iid
        rr=self._calibrated_beat_intervals(innovations,base_hz.squeeze(-1),target_cv.squeeze(-1))
        trace=[rr.detach()]
        for _ in range(5):
            _,_,mask=self._beatwise_phase_frequency(rr,time,start_fraction)
            rr=self._calibrated_beat_intervals(innovations,base_hz.squeeze(-1),target_cv.squeeze(-1),mask)
            trace.append(rr.detach())
        coordinate,frequency,mask=self._beatwise_phase_frequency(rr,time,start_fraction)
        if getattr(self,'review_capture',False): self.review_trace=trace
        return frequency,rr,mask,coordinate
    rhythm._review_hook=True
    AFPhysicsGenerator._beatwise_rhythm=rhythm
    if variant=='full_beat_cv':
        class BeatLoss(LossComputer):
            def forward(self,output,batch,generator,epoch,compute_physics=True):
                total,metrics=super().forward(output,batch,generator,epoch,compute_physics)
                coefficient=self.weights(epoch)['rhythm_condition']
                if compute_physics and coefficient>0:
                    f=output['instantaneous_frequency'].squeeze(-1)
                    target=generator.decode_conditions(batch['condition'])
                    period=f.clamp_min(1e-3).reciprocal()
                    old=F.smooth_l1_loss(f.mean(1),target[:,0]/60)+F.smooth_l1_loss(period.std(1,unbiased=False)/period.mean(1).clamp_min(1e-4),target[:,1])
                    new=beat_condition(output,batch['condition'],generator)
                    total=total+coefficient*(new-old)
                    metrics['diagnostic/legacy_rhythm_condition']=old.detach()
                    metrics['rhythm_condition']=new.detach();metrics['total']=total.detach()
                return total,metrics
        train.LossComputer=BeatLoss
    return original
