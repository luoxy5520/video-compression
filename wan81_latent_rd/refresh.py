"""Predict on complete refreshes, using each token's own preceding genuine observation."""
import math
import torch
from post_trajectory import Trajectory,unpack
from predictor81 import channels

TOKENS=21*30*52


def refresh_steps(n,warm,period,start=.0):
    last_warm=math.ceil(n*warm)
    return [k for k in range(last_warm,n+1,period) if k/n>=start]


def trained_inputs(clean,last_clean,previous_sigma,sigma,progress,center,scale):
    # Rows are in Wan unpatchify order. Predictor channels use C, patch_y, patch_x.
    gap=previous_sigma-float(sigma)
    forward_change=(clean-last_clean)/gap[:,None]
    current=channels(unpack(clean))
    derivative=channels(unpack(-forward_change))
    constants=current.new_tensor([sigma,progress])[:,None,None,None].expand(2,21,30,52)
    # Training used signed sigma_curr - sigma_prev for both derivative and scalar.
    raw=torch.cat((current,derivative,constants,-gap.reshape(1,21,30,52)),dim=0)
    return ((raw-center)/scale).unsqueeze(0),gap


class RefreshTrajectory(Trajectory):
    def __init__(self,*args):
        super().__init__(*args)
        spec=self.spec
        self.triggers=set(refresh_steps(self.n,spec["warmup"],spec["period"]))
        assert self.triggers<=self.full and min(self.triggers)>=2
        self.prior_sigma=self.ids.new_full((TOKENS,),float("nan"),dtype=torch.float32)
        self.prior_step=torch.zeros_like(self.ids)
        self.prior_clean=None
        self.prediction_events=[]

    def observe_prediction(self,clean,genuine):
        k=self.step
        if k in self.triggers:
            assert self.prior_clean is not None
            start,forward,end_forward,end=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
            start.record()
            model,center,scale=self.predictor
            with torch.autocast("cuda",enabled=False):
                x,gap=trained_inputs(clean,self.prior_clean,self.prior_sigma,self.sigma,k/self.n,center,scale)
                forward.record()
                score=model(x).float().flatten()
                end_forward.record()
                std,mean=torch.std_mean(score,unbiased=False)
                self.prediction=(score-mean)/std.clamp_min(1e-12)
            end.record()
            # Collect on-device; transfer only after the timed generation synchronizes.
            valid=genuine & (self.prior_step>0) & (self.prior_step<k) & (gap>0)
            audit=torch.stack((valid.sum().float(),genuine.sum().float(),gap.min(),gap.max(),
                               self.prior_step.min().float(),self.prior_step.max().float(),
                               std,self.prediction.mean(),self.prediction.std(unbiased=False),
                               torch.isfinite(self.prediction).sum().float()))
            self.prediction_events.append((k,start,forward,end_forward,end,audit))
        # A synthetic velocity or a cond-only CFG estimate never becomes a genuine observation.
        if self.prior_clean is None:
            self.prior_clean=clean.detach().clone()
        else:
            self.prior_clean=torch.where(genuine[:,None],clean,self.prior_clean)
        self.prior_sigma=torch.where(genuine,self.sigma,self.prior_sigma)
        self.prior_step=torch.where(genuine,k,self.prior_step)

    def prediction_audit(self):
        result=[]
        for k,start,forward,end_forward,end,audit in self.prediction_events:
            valid,current,lo,hi,first,last,rawstd,mean,std,finite=audit.cpu().tolist()
            assert int(valid)==int(current)==int(finite)==TOKENS and lo>0 and hi>=lo
            assert first>=1 and last<k and rawstd>0 and abs(mean)<1e-4 and abs(std-1)<1e-4
            result.append(dict(step=k,progress=k/self.n,genuine=int(current),valid=int(valid),finite=int(finite),
                               gap_min=lo,gap_max=hi,previous_step_min=int(first),previous_step_max=int(last),
                               raw_std=rawstd,z_mean=mean,z_std=std,
                               predictor_forward_ms=forward.elapsed_time(end_forward),
                               features_forward_normalization_ms=start.elapsed_time(end)))
        assert [a["step"] for a in result]==sorted(self.triggers)
        return result
