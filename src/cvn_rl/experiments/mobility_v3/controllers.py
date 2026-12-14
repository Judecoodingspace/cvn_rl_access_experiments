"""Shared real-action feedback, full runtime checkpoint and frozen evaluation."""
import copy
import gzip
import os
import pickle
from contextlib import contextmanager
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from cvn_rl.agents.shared_multi import SharedDQNAgent, SharedLSTMDDQNAgent
from cvn_rl.experiments.vt_pu_robustness_v1.policies import state_hash
from cvn_rl.experiments.dyna_esn_v4.agents import value_hash
from .dyna import MobilityDyna
from .protocol import save, load, sha


def rng_state():
    return (torch.get_rng_state().clone(), [x.clone() for x in torch.cuda.get_rng_state_all()])


def restore_rng(state):
    torch.set_rng_state(state[0]); torch.cuda.set_rng_state_all(state[1])


class Controller:
    def __init__(self, method, seed, contract, data=None):
        self.method, self.seed, self.last = method, int(seed), None
        if method == 'proposed_esn_ddqn':
            self.policy = data.old_esn(seed)
        elif method == 'ddqn_no_esn':
            self.policy = SharedDQNAgent(method,10,10,seed,double_q=True,esn=False,learning_rate=.001,gamma=.97)
        elif method == 'lstm_ddqn':
            self.policy = SharedLSTMDDQNAgent(method,10,10,seed,hidden_size=128,sequence_length=32,burn_in=8,
                                              learning_rate=.001,warmup=512,batch_size=128)
        elif method == 'dyna_esn_B_mobility77':
            with threadpool_limits(limits=1,user_api='blas'):
                self.policy = MobilityDyna(seed,contract['agents'][method]['settings'])
        else:
            raise ValueError('method not in four-method whitelist')
        if not self.is_dyna:
            self.policy.device = torch.device('cuda')
            self.policy._ensure_initialized(np.zeros((10,77)))
        self.policy.reset_episode()

    @property
    def is_dyna(self): return self.method == 'dyna_esn_B_mobility77'
    @property
    def steps(self): return self.policy.env_steps

    def reset(self):
        if self.is_dyna and self.policy.buffer:
            raise AssertionError('episode reset with pending Dyna block')
        self.policy.reset_episode(); self.last = None

    def mode(self, evaluation):
        self.policy.eval_mode = evaluation
        if not self.is_dyna:
            self.policy.q_net.train(not evaluation); self.policy.target_net.train(not evaluation)

    def select(self, obs, infos):
        actions = self.policy.select_actions(obs,infos)
        if any(not i['action_mask'][a] for i,a in zip(infos,actions)):
            raise AssertionError('illegal policy action')
        self.last = (obs,infos)
        return actions

    def observe(self, actions, reward, nxt, done, infos):
        if self.policy.eval_mode: raise AssertionError('feedback during frozen evaluation')
        if self.last is None: raise AssertionError('missing own real request prefix')
        if self.is_dyna:
            self.policy.observe(actions,reward,nxt,done,infos)
            if self.steps % 500 == 0:
                with threadpool_limits(limits=1,user_api='blas'):
                    self.policy.train_block()
        else:
            old, old_infos = self.last
            self.policy.observe_batch(old,actions,reward,nxt,done,old_infos,infos)
        self.last = None

    def parameters_hash(self):
        if self.is_dyna: return self.policy.parameter_hash()
        if self.method == 'proposed_esn_ddqn': return state_hash(self.policy)
        return value_hash((self.policy.q_net.state_dict(),self.policy.target_net.state_dict()))

    def runtime_hash(self):
        p = self.policy
        if self.is_dyna: return value_hash((p.runtime_hash(),self.last,rng_state()))
        replay = p.replay.streams if hasattr(p.replay,'streams') else p.replay.data
        return value_hash((self.parameters_hash(),p.optimizer.state_dict(),replay,p.snapshot_runtime_state(),
            p.env_steps,getattr(p,'episode_id',None),getattr(p,'gradient_updates',None),self.last,rng_state(),
            p.q_net.training,p.target_net.training))

    def learning_hash(self):
        # Independent continuations have different measured wall times. Keep
        # every learning/RNG/hidden/buffer field, exclude only timing telemetry.
        if not self.is_dyna: return self.runtime_hash()
        state={k:v for k,v in vars(self.policy).items() if k not in ['model_seconds','q_seconds','last_block_diagnostics']}
        diag=self.policy.last_block_diagnostics
        state['last_block_diagnostics']=None if diag is None else {k:v for k,v in diag.items() if not k.endswith('_seconds')}
        return value_hash((state,self.last,rng_state()))

    def flatten(self):
        if not self.is_dyna:
            for net in [self.policy.q_net,self.policy.target_net]:
                if hasattr(net,'lstm'): net.lstm.flatten_parameters()

    def updates(self):
        p = self.policy
        if self.is_dyna:
            return dict(q_updates=p.q_optimizer.t,model_updates=p.e_optimizer.t,
                real_transitions=p.unique_real_seen,model_candidates=p.generated,model_accepted=p.accepted,
                real_presentations=p.real_presentations,synthetic_presentations=p.synthetic_presentations)
        steps = [int(x['step'].item()) for x in p.optimizer.state.values() if 'step' in x]
        return dict(q_updates=max(steps,default=0),model_updates=0,real_transitions=self.steps*10,
                    model_candidates=0,model_accepted=0)


@contextmanager
def frozen(controller):
    before = controller.runtime_hash()
    snapshot, rng = pickle.dumps(controller,protocol=5), rng_state()
    try:
        controller.mode(True)
        yield
    finally:
        restored = pickle.loads(snapshot)
        controller.__dict__.clear(); controller.__dict__.update(restored.__dict__)
        controller.flatten()
        restore_rng(rng)
        if controller.runtime_hash()!=before:
            raise AssertionError('frozen evaluation did not restore full runtime/RNG')


def checkpoint(ctx, path, controller, compact=False, **meta):
    path.parent.mkdir(parents=True,exist_ok=True)
    out = copy.deepcopy(controller) if compact else controller
    if compact:
        p = out.policy
        if out.is_dyna: p.buffer=[]; p.last=None
        else:
            if hasattr(p.replay,'streams'):
                p.replay.streams={i:[] for i in range(10)}; p.replay.candidates=[]
            else: p.replay.data.clear()
            p.optimizer.state.clear()
        out.last=None
    payload = dict(signature=ctx['signature'],preflight=ctx['preflight'],method=out.method,seed=out.seed,
        steps=out.steps,compact=compact,controller=out,rng=rng_state(),meta=meta)
    tmp = path.with_name(path.name+'.partial')
    with gzip.open(tmp,'wb',compresslevel=1) as f: pickle.dump(payload,f,protocol=5)
    os.replace(tmp,path)
    return save(ctx,path.with_suffix('.json'),dict(path=str(path),file_sha256=sha(path),steps=out.steps,
        compact=compact,method=out.method,seed=out.seed,parameter_hash=out.parameters_hash(),
        runtime_hash=None if compact else out.runtime_hash(),meta=meta))


def restore(ctx, path, resume=False):
    meta = load(ctx,path.with_suffix('.json'))
    if sha(path)!=meta['file_sha256']: raise ValueError('checkpoint file changed')
    with gzip.open(path,'rb') as f: p=pickle.load(f)
    if p['signature']!=ctx['signature'] or p['preflight']!=ctx['preflight'] or (resume and p['compact']):
        raise ValueError('checkpoint identity/resume eligibility differs')
    c = p['controller']
    c.flatten()
    if c.method!=meta['method'] or c.seed!=meta['seed'] or p['compact']!=meta['compact']:
        raise AssertionError('checkpoint task/schema differs')
    if c.parameters_hash()!=meta['parameter_hash'] or c.steps!=meta['steps']:
        raise AssertionError('checkpoint parameters differ')
    if resume:
        restore_rng(p['rng'])
        if c.runtime_hash()!=meta['runtime_hash']: raise AssertionError('full checkpoint runtime differs')
    return c,p['meta']
