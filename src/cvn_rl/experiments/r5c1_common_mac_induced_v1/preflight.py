"""Small real-learning, checkpoint, ACK, causal allocation and regression checks."""
import copy
import gc
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from ..r5c1_framework_v1.protocol import runtime,tree_hash,sha
from ..r5c1_framework_v1.checkpoint import save,load
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v1.metrics import independent_reduce
from ..r5c1_framework_v3.runner import initialize_tracking,training_step
from ..r5c1_framework_v3.engine import audit_event,frozen_weights
from .protocol import ROOT,RUN,TECH,PROOF,read,write,sources,specification
from .engine import build,state_hash,evaluate,Engine,evaluation_clone
from .runner import validation,milestone


def stripped(events):
    return [{k:v for k,v in e.items() if k!='allocator_seconds'} for e in events]


def preflight():
    runtime();spec=specification();binding=sources();started=time.perf_counter()
    folder=TECH/time.strftime('%Y%m%d_%H%M%S');folder.mkdir(parents=True,exist_ok=False)
    existed=RUN.exists();tech=spec['technical'];evidence=[]
    result=subprocess.run([sys.executable,'-m','pytest','tests/test_r5c1_common_mac_induced_v1.py','-q',
        '--junitxml='+str(folder/'unit_tests.xml'),'--basetemp='+str(ROOT/'tmp/common_mac_induced_pytest_private'/folder.name),
        '-o','cache_dir='+str(ROOT/'tmp/common_mac_induced_pytest_private/cache')],cwd=ROOT,capture_output=True,text=True)
    (folder/'unit_tests.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:raise AssertionError('unit tests failed; inspect unit_tests.log')
    engine=build('A1',tech['policy_root']);initialize_tracking(engine);initial=frozen_weights(engine)
    engine.start(tech['train_seeds'][0],800,200,split='common_mac_technical')
    updates={};events=[];checked_ack=0;pending_resume=False;physical_extra=0
    begin=time.perf_counter()
    while engine.controlled<1200:
        if engine.t==engine.slots:engine.start(tech['train_seeds'][1],800,200,split='common_mac_technical')
        event=training_step(engine)
        # Technical episodes have 600 controls, unlike the formal 5000-slot
        # episodes. Close the remaining 100-slot accounting window at reset.
        if engine.t==engine.slots and engine.preview['window'] is not None:
            item=engine.preview['window'].export()
            item.update(controlled=engine.controlled,reward_per_VT_slot=engine.preview['window_reward']/(10*item['slots']))
            engine.preview['training_windows'].append(item)
            engine.preview['window']=None;engine.preview['window_reward']=0.
        if engine.t>engine.passive:
            assert np.array_equal(event['policy_requested_actions'],np.array([p.action for p in engine.last_proposals]))
            for v,a in enumerate(engine.agents.members):
                ack=np.zeros(10,bool)
                for other in range(10):
                    if other!=v and event['served_bits'][other]>0:ack[event['channels'][other]]=True
                expected=event['busy'].astype(int)+ack.astype(int)
                np.testing.assert_array_equal(a.history[-1],expected)
            checked_ack+=1
        if engine.controlled==320 and engine.t>engine.passive and not pending_resume:
            save(folder/'pending',engine,1,binding)
            restored,_=load(folder/'pending')
            left=[training_step(engine) for _ in range(16)];right=[training_step(restored) for _ in range(16)]
            assert tree_hash(stripped(left))==tree_hash(stripped(right)) and state_hash(engine)==state_hash(restored)
            physical_extra+=16;pending_resume=True;del restored
            a,_=load(folder/'pending');b,_=load(folder/'pending');t=b.t
            b.env.bundle.arrays['occupancy'][t:]=~b.env.bundle.arrays['occupancy'][t:]
            b.env.bundle.arrays['gain_bs_true'][t:]*=1.7;b.env.bundle.arrays['gain_pu_true'][t:]*=1.3
            ea=a.step();eb=b.step();physical_extra+=2
            assert tree_hash(a.last_proposals)==tree_hash(b.last_proposals)
            assert np.array_equal(ea['initial_grants'],eb['initial_grants'])
            np.testing.assert_array_equal(ea['proxy_bits'],eb['proxy_bits'])
            del a,b
        if engine.controlled in [600,1200] and engine.t==engine.slots:
            assert all(a.q_updates==engine.controlled for a in engine.agents.members)
            print(f'PREFLIGHT A1 {engine.controlled}/1200: actual Q and predictor updates verified',flush=True)
    train_seconds=time.perf_counter()-begin
    assert frozen_weights(engine)!=initial
    assert all(a.q_updates==1200 and a.online_updates==120 for a in engine.agents.members)
    assert all(torch.isfinite(v).all() for a in engine.agents.members for v in a.model.state_dict().values())
    save(folder/'terminal',engine,1,binding)
    restored,_=load(folder/'terminal')
    engine.start(tech['train_seeds'][1]+1,800,200,split='common_mac_reset')
    restored.start(tech['train_seeds'][1]+1,800,200,split='common_mac_reset')
    left=[training_step(engine) for _ in range(216)];right=[training_step(restored) for _ in range(216)]
    physical_extra+=432
    assert tree_hash(stripped(left))==tree_hash(stripped(right)) and state_hash(engine)==state_hash(restored)
    del restored
    before=state_hash(engine);technical_spec=copy.deepcopy(spec)
    technical_spec['evaluation'].update(seed=tech['validation_seed'],score_slots=64)
    task=folder/'tasks/A1';save(task/'active',engine,1,binding)
    validation(engine,task,technical_spec);assert state_hash(engine)==before
    r=read(task/'validation'/f's{engine.controlled}'/f'{tech["validation_seed"]}.json')
    assert r['Q_updates']==0 and r['online_predictor_updates']>0
    milestone(task,engine.controlled);milestone(task,engine.controlled)
    # Known A2 checkpoint must reproduce the already measured queue-only MAC.
    parent,_=load(ROOT/'results/revision_round2/r5c1_proposed_only_v4_20k_20261022/tasks/A2/active')
    template=build('A2',tech['policy_root'])
    clone=evaluation_clone(parent,66226003);clone.__class__=Engine
    clone.guide.__class__=type(template.guide)
    clone.start(66226003,5200,200,500,'v3_preview_train');records=[];before_weights=frozen_weights(clone)
    while clone.t<1500:
        e=clone.step();audit_event(clone,e)
        if clone.t>500:records.append(e)
    score=clone.scored.export();ref=read(ROOT/'reports/revision_round2/r5c1_ol_mac_guard_probe_v1_20261023/queue_only_66226003.json')
    assert tree_hash(score)==tree_hash(ref['score']) and clone.physical_hash==ref['physical_hash']
    assert frozen_weights(clone)==before_weights
    assert independent_reduce(records,score['queue_start'])['counts']==score['counts']
    assert RUN.exists()==existed
    receipt=dict(passed=True,unit_tests=4,actual_training=True,Q_updates_per_vehicle_at_1200=1200,
        native_online_updates_per_vehicle_at_1200=120,pending_checkpoint_next16_exact=pending_resume,
        reset_next216_exact=True,current_future_truth_requests_and_grants_unchanged=True,legal_ACK_checks=checked_ack,
        validation_parent_unchanged=True,Q_frozen_but_online_prediction_active_in_validation=True,
        DDQN_common_MAC_matches_saved_queue_only_score=True,manual_run_started=False,endpoint_test_opened=False,
        nominal_training_physical_slots=1600,extra_training_physical_slots=450,validation_physical_slots=564,
        DDQN_frozen_regression_physical_slots=1500,total_physical_slots=4114,
        technical_training_seconds=train_seconds,wall_seconds=time.perf_counter()-started)
    write(folder/'receipt.json',receipt)
    # Explicit persistent evidence only; never include pytest-owned scratch.
    evidence=[folder/'receipt.json',folder/'unit_tests.log',folder/'unit_tests.xml']
    for d in [folder/'pending',folder/'terminal',task/'active',task/'milestones'/f's{engine.controlled}']:
        m=read(d/'commit.json');evidence.extend([d/'commit.json',d/m['payload'],d/m['ledger']])
    evidence+=list((task/'validation').glob('s*/*.json'))
    verify_manifest(binding)
    proof=dict(passed=True,sources=binding,evidence={p.relative_to(ROOT).as_posix():sha(p) for p in evidence},
        technical_root=str(folder),receipt=receipt,manual_run_started=False,endpoint_test_opened=False)
    write(PROOF,proof)
    return dict(passed=True,technical_root=str(folder),receipt=receipt)
