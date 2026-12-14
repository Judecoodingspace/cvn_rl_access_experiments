"""Scientific and lifecycle counterexamples; all fixtures are technical evidence."""
import copy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch
from cvn_rl.experiments.r5c1_framework_v1 import protocol as p
from cvn_rl.experiments.r5c1_framework_v1.schemas import ActionProposal, DecisionContext, CompletedTransition, frozen
from cvn_rl.experiments.r5c1_framework_v1.environment import AccessEnvironment
from cvn_rl.experiments.r5c1_framework_v1.measurements import Measurements, feature_row
from cvn_rl.experiments.r5c1_framework_v1.mac import mask, order
from cvn_rl.experiments.r5c1_framework_v1.predictors import Guidance, T00, occupancy_model, MCP
from cvn_rl.experiments.r5c1_framework_v1.induced import ReLULSTM, InducedLearner, historical_sum, table_key
from cvn_rl.experiments.r5c1_framework_v1.har_ddpg import HARLearner
from cvn_rl.experiments.r5c1_framework_v1.proposed import ProposedLearner
from cvn_rl.experiments.r5c1_framework_v1.engine import Engine
from cvn_rl.experiments.r5c1_framework_v1.evaluation import evaluate
from cvn_rl.experiments.r5c1_framework_v1.checkpoint import save, load
from cvn_rl.experiments.r5c1_framework_v1.metrics import Counters, pool
from cvn_rl.simulation.revision_physics import generate


@pytest.fixture(scope='session',autouse=True)
def cpu():
    p.runtime()


def ctx(dim=54,vehicle=0,busy=None):
    local=np.ones(11,bool); nominal=np.ones(21,bool)
    return DecisionContext(vehicle,200,0,6000,frozen(np.linspace(0,1,dim,dtype=np.float32)),
        frozen(nominal),frozen(local),frozen(np.zeros(10,bool) if busy is None else busy),True,frozen(np.ones(10)))


def transitions(count=128,dim=54,latent=True):
    rng=np.random.default_rng(12); result=[]
    for i in range(count):
        c=replace(ctx(dim),observation=frozen(rng.random(dim).astype(np.float32)))
        nxt=replace(c,observation=frozen(rng.random(dim).astype(np.float32)))
        proposal=ActionProposal(i%10,.7,1+i%10,rng.uniform(-1,1,8).astype(np.float32) if latent else None)
        result.append(CompletedTransition(0,c,proposal,float(rng.random()),nxt,i%9==0))
    return result


def bundle(slots=240):
    b=generate(p.physical_entry(),65105001,slots,10,'technical_fixture')
    a=b.arrays
    a['arrivals'][:]=False; a['sensing_idle'][:]=1; a['occupancy'][:]=False
    a['cap_mw'][:]=1; a['gain_bs_true'][:]=1e-9; a['gain_pu_true'][:]=1e-9
    a['bandwidth_mhz'][:]=10; a['noise_mw'][:]=1e-9; a['pu_to_vt_interference_mw'][:]=0
    return b


class ConstantDQI:
    def __call__(self,x):
        assert x.shape==(200,40)
        return np.full(10,.5)


def guidance(row):
    with p.initialized(2):
        pu=occupancy_model().eval().requires_grad_(False)
        mcp=MCP().eval().requires_grad_(False)
    return Guidance(row,ConstantDQI(),pu,mcp,np.full(10,1e-5))


def test_protocol_and_declared_seeds(tmp_path):
    from cvn_rl.experiments.r5c1_framework_v1.runner import CONFIG
    assert len(p.tasks())==20 and p.verify_config(CONFIG)
    assert len({p.seed(65106101,row,v,purpose) for row in p.ROWS for v in range(11) for purpose in p.PURPOSE})==4*11*7
    bad=p.read(CONFIG); bad['gamma']=.99
    path=tmp_path/'bad.json'; p.write(path,bad)
    with pytest.raises(ValueError,match='unknown'):
        p.verify_config(path)


def test_legal_masks_and_rotation():
    local,_=mask('A',np.full(10,.5),np.ones(10),np.ones(10,bool),True)
    assert local.sum()==1
    local,_=mask('B',np.ones(10),np.full(10,.2),np.ones(10,bool),True)
    assert local.sum()==1
    assert all(set(order(t))==set(range(10)) for t in range(10))
    assert len({int(order(t)[0]) for t in range(10)})==10


@pytest.mark.parametrize('busy',[False,True])
def test_OL_MAC_defer_and_busy_ACK(busy):
    b=bundle(); b.arrays['occupancy'][0,0]=busy
    b.arrays['contention_priority'][0,:,0]=np.arange(10)
    e=AccessEnvironment(b,'A'); e.begin(0,False)
    e.queues[0].append([32000.,0]); e.queues[1].append([32000.,0])
    actions=[ActionProposal(0,1.,1),ActionProposal(0,1.,1)]+[ActionProposal()]*8
    r=e.execute(0,actions)
    assert r['transmitted'].sum()==1 and r['transmitted'][0]
    assert r['contention_lost'][1] and r['dropped'].sum()==0
    assert (r['served_bits'][0]>0)==(not busy)
    assert r['served_bits'][1]==0 and len(e.queues[1])==1


def test_UL_continuous_power_enters_both_paths_and_clip():
    outputs=[]
    for power in [.25,.5,1.]:
        b=bundle(); a=b.arrays; a['occupancy'][0,0]=True; a['pu_tolerance_mw'][0,0]=.3e-9; a['cap_mw'][0,0,0]=.5
        e=AccessEnvironment(b,'B'); e.queues[0].append([32000.,0]); e.begin(0,False)
        r=e.execute(0,[ActionProposal(0,power,1)]+[ActionProposal()]*9); outputs.append(r)
        assert r['interference_mw'][0]==pytest.approx(min(power,.5)*1e-9)
        assert r['served_bits'][0]==pytest.approx(10000*np.log2(1+min(power,.5)))
    assert not outputs[0]['pu_violation'][0] and outputs[1]['pu_violation'][0]
    assert outputs[2]['clip'][0] and outputs[2]['served_bits'][0]==outputs[1]['served_bits'][0]


def test_zero_UL_does_not_transmit_but_is_request():
    b=bundle(); e=AccessEnvironment(b,'B'); e.queues[0].append([32000.,0]); e.begin(0,False)
    r=e.execute(0,[ActionProposal(0,0.,1)]+[ActionProposal()]*9)
    assert r['attempted'][0] and not r['transmitted'][0] and e.load[0]==.1


def test_measurement_cutoff_and_feature_reference():
    b=bundle(); first=Measurements(b,10.)
    for t in range(201):
        view=first.at(t)
    original=copy.deepcopy(view)
    b.arrays['snr_db'][200:]+=100; b.arrays['gain_bs_true'][200:]*=100
    b.arrays['occupancy'][200:]=True
    second=Measurements(b,10.)
    for t in range(201):
        changed=second.at(t)
    assert view.cutoff==199 and not view.features.flags.writeable
    assert np.array_equal(original.features,changed.features)
    assert np.array_equal(original.amplitude_history,changed.amplitude_history)
    assert np.array_equal(original.idle_history,changed.idle_history)
    from cvn_rl.experiments.r5c2_v2.data import raw_features
    assert np.array_equal(np.array([feature_row(b.arrays,t) for t in range(200)]).reshape(200,10,4),raw_features(b)[:200])


def test_T00_actual_weights_joint_encoding_and_legacy_forward():
    predictor=T00(); b=bundle(); x=np.array([feature_row(b.arrays,t) for t in range(200)])
    value=predictor(x)
    assert value.shape==(10,) and np.all((value>=0)&(value<=1))
    from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
    path=p.ROOT/p.contract()['proposed']['dqi']['model_path']; meta=p.read(path.with_suffix('.meta.json'))
    legacy=FrozenDQIV2(path,meta,p.read(path.parents[2]/'data/preprocessing.json'))
    np.testing.assert_allclose(value,legacy.predict_windows(x,[200])[0],rtol=1e-5,atol=1e-6)
    with pytest.raises(ValueError):
        predictor(x[:,:4])


def test_relu_gates_hand_calculation():
    cell=ReLULSTM(1,1)
    with torch.no_grad():
        cell.gates.weight.zero_(); cell.gates.bias.copy_(torch.tensor([.4,.3,.5,.2]))
    h,c=cell.step(torch.zeros(1,1),torch.zeros(1,1),torch.zeros(1,1))
    expected_c=.4*np.tanh(.2)
    assert float(c.detach())==pytest.approx(expected_c)
    assert float(h.detach())==pytest.approx(.5*np.tanh(expected_c))
    with torch.no_grad():
        cell.gates.bias[0]=-1
    _,c2=cell.step(torch.zeros(1,1),h,c)
    assert float(c2.detach())==pytest.approx(.3*expected_c)


def test_induced_ACK_sum_own_exclusion_and_domain():
    busy=np.zeros(10,bool); ack=np.zeros((10,10),bool); ack[0,2]=True
    x=historical_sum(busy,ack)
    assert x[0,2]==0 and x[1,2]==1
    busy[2]=True
    with pytest.raises(ValueError,match='disjoint'):
        historical_sum(busy,ack)


def test_induced_raw_Q_target_and_frozen_Q_online_predictor():
    a=InducedLearner(65105001,0); current=ctx(0)
    nxt=replace(current,sensed_busy=frozen(np.r_[True,np.zeros(9,bool)]),local_mask=frozen(np.r_[True,True,np.zeros(9,bool)]))
    a.table[table_key(current)]=np.full(11,-5.)
    a.table[table_key(nxt)]=np.r_[-3.,-2.,np.full(9,1000.)]
    tr=CompletedTransition(0,current,ActionProposal(0,1.,1),1.,nxt,False)
    a.observe(tr)
    assert a.table[table_key(current)][1]==pytest.approx(-5+.2*(1+.9*(-2)+5))
    for t in range(24):
        a.feedback(np.full(10,t%2,np.float32))
    before=p.tree_hash(a.model.state_dict()); q=p.tree_hash(a.table)
    a.eval_mode=True; a.select(current); a.observe(tr)
    assert before!=p.tree_hash(a.model.state_dict()) and p.tree_hash(a.table)==q and a.online_updates==1


def test_HAR_losses_gradients_and_true_latent_replay():
    a=HARLearner(65105001,0)
    for tr in transitions():
        a.observe(tr)
    old={name:p.tree_hash(module.state_dict()) for name,module in [('har',a.har),('actor',a.actor),('critic',a.critic)]}
    latent=p.tree_hash([t.proposal.latent for t in a.replay])
    before=copy.deepcopy(a.target_actor.state_dict())
    a.har_step(); a.learn()
    assert all(np.isfinite(v) for v in a.last_losses.values())
    for name,module in [('har',a.har),('actor',a.actor),('critic',a.critic)]:
        assert old[name]!=p.tree_hash(module.state_dict())
    assert latent==p.tree_hash([t.proposal.latent for t in a.replay])
    for key,t in a.target_actor.state_dict().items():
        torch.testing.assert_close(t,before[key]*.995+a.actor.state_dict()[key]*.005,rtol=1e-6,atol=1e-8)
    state=torch.rand(4,54)
    losses=a.har.loss_terms(state,torch.zeros(4,dtype=torch.long),torch.zeros(4),state,torch.ones(4,dtype=torch.bool))
    assert float(losses[2].detach())==0


def test_warmup_does_not_fabricate_latents():
    a=HARLearner(65105001,0)
    for tr in transitions(128,latent=False):
        a.observe(tr)
    a.learn()
    assert len(a.raw)==128 and len(a.replay)==0 and a.ddpg_updates==0


def test_DDQN_matches_existing_update_and_target_clock():
    a=ProposedLearner(65105001,'B2')
    for i,tr in enumerate(transitions(dim=88,latent=False)):
        # UL nominal action map, rather than the local HAR map.
        a.observe(replace(tr,proposal=ActionProposal(tr.proposal.channel,.7,2+2*tr.proposal.channel)))
    reference=copy.deepcopy(a.core)
    reference._update_network(); a.learn(4)
    assert p.tree_hash(reference.q_net.state_dict())==p.tree_hash(a.core.q_net.state_dict())
    a.learn(200)
    assert p.tree_hash(a.core.q_net.state_dict())==p.tree_hash(a.core.target_net.state_dict())
    a.eval_mode=True
    c=replace(ctx(88),mask=frozen(np.r_[False,False,True,np.zeros(18,bool)]),cap_mw=frozen(np.full(10,.3333333333333)))
    proposal=a.select(c)
    assert proposal.power_mw==c.cap_mw[0]


class SequentialPolicy:
    def __init__(self):
        self.records=[]; self.clocks=[]
    def select(self,c):
        action=int(np.flatnonzero(c.local_mask)[1]) if c.local_mask.sum()>1 else 0
        return ActionProposal(action-1,float(action>0),0 if not action else 2+2*(action-1))
    def observe(self,tr):
        self.records.append(tr)
    def learn(self,clock):
        self.clocks.append(clock)


def test_UL_next_mask_is_actual_turn_not_all_free():
    e=Engine('B2',65105001,guidance('B2'),10.); e.start(65105001,202)
    e.env.bundle.arrays['cap_mw'][:]=1; e.env.bundle.arrays['arrivals'][:]=True
    policy=SequentialPolicy(); e.agents.members=[policy]
    e.run()
    records=[tr for tr in policy.records if tr.vehicle==0 and not tr.terminal]
    assert len(records)==1
    next_context=records[0].next_context
    assert next_context.observation[-1]==1 and next_context.local_mask.sum()==2
    assert next_context.local_mask[10] and not next_context.local_mask[1]
    assert all(x is None for x in e.pending) and policy.clocks==[1,2]


def test_save_resume_exact_updates_and_corruption_rejected(tmp_path):
    e=Engine('A2',65105001,guidance('A2'),10.); e.start(65105001,240)
    e.run(215)
    save(tmp_path,e,1)
    restored,meta=load(tmp_path)
    left=[e.step() for _ in range(8)]; right=[restored.step() for _ in range(8)]
    assert p.tree_hash(e.agents)==p.tree_hash(restored.agents)
    assert p.tree_hash(left)==p.tree_hash(right)
    assert e.env.inventory()==restored.env.inventory()
    with (tmp_path/meta['payload']).open('ab') as f:
        f.write(b'corrupt')
    with pytest.raises(ValueError,match='digest'):
        load(tmp_path)


def test_eval_clone_preserves_parent_and_resets_induced_online():
    e=Engine('A1',65105001,guidance('A1'),10.)
    e.start(65105001,205); e.run()
    parent=e.training_hash()
    a=evaluate(e,65105002,3); b=evaluate(e,65105002,3)
    assert a['score']==b['score'] and a['online_updates']>0
    assert parent==e.training_hash()


def test_compact_final_keeps_induced_optimizer_and_refuses_resume(tmp_path):
    from cvn_rl.experiments.r5c1_framework_v1.runner import compact
    e=Engine('A1',65105001,guidance('A1'),10.); e.start(65105001,201); e.run()
    final=compact(e)
    assert final.agents.members[0].optimizer is not None and not final.agents.members[0].windows
    save(tmp_path,final,1,resume_eligible=False)
    with pytest.raises(ValueError,match='evaluation-only'):
        load(tmp_path)
    assert load(tmp_path,False)[0].row=='A1'


def test_metrics_pool_counts_and_carry_inventory():
    e=AccessEnvironment(bundle(),'A'); c=Counters(e.inventory())
    e.bundle.arrays['arrivals'][0,0]=True
    e.begin(0,True); event=e.execute(0,[ActionProposal(0,1.,1)]+[ActionProposal()]*9); c.add(event)
    report=c.export(); assert report['counts']['generated']==1 and report['counts']['dropped']==0
    assert report['queue_end']['packets']==1 and report['overflow_PLR']==0
    assert report['PU_active_risk'] is None
    second=copy.deepcopy(report); second['counts']['generated']=9; second['counts']['dropped']=9
    assert pool([report,second])['overflow_PLR']==.9


def test_source_manifest_recursive_and_release_guard():
    from cvn_rl.experiments.r5c1_framework_v1.sources import manifest,verify_existing
    from cvn_rl.experiments.r5c1_framework_v1.runner import paths,require_release
    assert verify_existing()['verified']==28
    files=manifest()
    assert 'src/cvn_rl/agents/torch_agents.py' in files
    assert 'src/cvn_rl/simulation/revision_physics_spec.py' in files
    with pytest.raises((FileNotFoundError,ValueError)):
        require_release(paths())
