"""Read old Reference data; generate new inputs only inside the new namespace."""
from dataclasses import replace
from pathlib import Path
import numpy as np

from cvn_rl.simulation.revision_physics import generate, save_bundle, load_bundle
from cvn_rl.simulation.revision_physics_spec import array_hash
from cvn_rl.simulation.revision_scenarios import observation_variant
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import load_view, world_entry
from cvn_rl.experiments.vt_pu_robustness_v1.guidance import configure_trace, load_predictor, FIELDS
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import causal_markov_theta, replace_theta
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import calibrated_bundle
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import trace_with_cap
from cvn_rl.experiments.vt_pu_service_training_v1.environment import make_env
from cvn_rl.experiments.vt_pu_service_training_v1 import engine as service
from .protocol import ROOT, read, sha, save, load

R = ROOT/'results/revision_round2'
OLD = R/'r2_r02c01_r05c03_vt_pu_robustness_v1'
SERVICE = R/'r2_r02c01_r05c03_vt_pu_service_training_v1'
FORMAL = R/'r2_r05c02_dqi_sensitivity_v2'


class Data:
    def __init__(self, ctx):
        self.ctx = ctx
        self.parameters = read(R/'r2_r02c01_r05c03_vt_pu_joint_protection_pilot_v1/calibration_frozen.json')['parameters']
        formal = read(FORMAL/'resolved_protocol.json')
        cfg = read(ROOT/'configs/r2_r02c01_r05c03_vt_pu_robustness_v1.json')
        model = read(FORMAL/'model_index.json')['T00']
        prepared = read(R/'r2_r05c02_training_diagnosis_v1/prepared.json')
        self.base = dict(root=OLD, signature=read(OLD/'protocol_frozen.json')['signature'],
            config={**cfg, 'torch_threads':4, 'device':'cuda'}, formal=formal,
            formal_root=FORMAL, model=model, prepared=prepared)
        self.service = dict(root=SERVICE, config=read(ROOT/'configs/r2_r02c01_r05c03_vt_pu_service_training_v1.json'),
            signature=read(SERVICE/'protocol_frozen.json')['signature'], base=self.base, parameters=self.parameters)
        self.predictor = None

    def env(self, b, tr, margins, warmup=0):
        return make_env(self.base, tr, b, self.parameters, margins, 'service_3200b', 3200., warmup)

    def training(self, seed):
        return service.load_training_case(self.service, seed)

    def old_esn(self, seed):
        result = read(SERVICE/f'training/T_service_3200b_p{seed}/result.json')
        return service.load_checkpoint(self.service, result['task'], result['checkpoints'][-1])

    def evaluation(self, speed, seed):
        if not self.ctx['preflight'] and speed in [60,120]:
            cid = 'reference_60' if speed==60 else 'high120_reference'
            condition = next(c for c in self.base['config']['conditions'] if c['condition_id']==cid)
            b = load_view(self.base, condition, seed)
            tr = configure_trace(self.base, b, speed, seed)
        else:
            b, tr = self.generated(speed, seed)
        tr = replace_theta(tr, causal_markov_theta(tr.occupancy,.2,.2,1,start_slot=50), {'source':'P2_frozen_rule'})
        b, margins = calibrated_bundle(b, self.parameters)
        return b, trace_with_cap(tr,b), margins

    def legacy(self, speed, seed):
        # Preflight old-episode replay must read the old 60/120 arrays exactly.
        mode = self.ctx['preflight']; self.ctx['preflight'] = False
        try:
            return self.evaluation(speed,seed)
        finally:
            self.ctx['preflight'] = mode

    def generated(self, speed, seed):
        folder = self.ctx['root']/f'inputs/speed{speed}/eval{seed}'
        marker = folder/'case.json'
        if marker.exists():
            m = load(self.ctx,marker)
            for name, expected in m['files'].items():
                if sha(folder/name)!=expected: raise ValueError('new input file differs')
            b = load_bundle(folder)
            with np.load(folder/'guidance.npz',allow_pickle=False) as z:
                arrays = {k:z[k] for k in z.files}
            if b.physical_hash()!=m['physical_hash'] or array_hash(arrays)!=m['guidance_hash']:
                raise ValueError('new input arrays differ')
            return b,replace(b.trace(),**arrays)
        condition = dict(condition_id=f'reference_{speed}',speed_kmh=speed,changes={})
        entry = world_entry(self.base['formal']['entry'],condition)
        truth = generate(entry, seed, 5500, 10, 'vt_pu_formal')
        b, _ = observation_variant(truth, entry, {})
        save_bundle(folder,b); tr = b.trace()
        if self.predictor is None: self.predictor = load_predictor(self.base)
        fill_dqi(b,tr,self.predictor,10,dict(scale=1.,rule='exp'),self.base['formal']['entry'])
        tr = replace_theta(tr,causal_markov_theta(tr.occupancy,.2,.2,1,start_slot=50),{'source':'P2_frozen_rule'})
        arrays = {k:getattr(tr,k) for k in FIELDS}
        np.savez_compressed(folder/'guidance.npz',**arrays)
        save(self.ctx,marker,dict(speed_kmh=speed,seed=seed,entry=entry,physical_hash=b.physical_hash(),
            guidance_hash=array_hash(arrays), files={n:sha(folder/n) for n in ['physical.npz','manifest.json','guidance.npz']}))
        return b,tr


def prefix(b,tr,margins,slots):
    arrays = {k:v[:slots] for k,v in b.arrays.items()}
    part = replace(b,arrays=arrays,slots=slots,future_slots=0)
    fields = {k:v[:slots] for k,v in vars(tr).items() if isinstance(v,np.ndarray) and v.ndim and len(v)==b.slots}
    return part,replace(tr,**fields),margins[:slots]
