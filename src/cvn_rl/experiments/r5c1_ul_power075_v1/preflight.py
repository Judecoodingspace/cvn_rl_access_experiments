"""Real technical DDQN learning with native current/next masks and restart tests."""
import copy
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from ..r5c1_framework_v1.protocol import runtime,tree_hash,sha
from ..r5c1_framework_v1.checkpoint import save,load
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v1.cost import check_resources
from ..r5c1_framework_v3.runner import initialize_tracking,training_step,snapshot
from ..r5c1_framework_v3.engine import frozen_weights
from ..r5c1_framework_v4.preflight import check_replay
from .protocol import ROOT,RUN,TECH,PROOF,read,write,sources,specification,baseline_inputs
from .engine import build,state_hash,check_power
from .runner import validation,milestone
from .reporting import render


def clean(events):return [{k:v for k,v in e.items() if k!='allocator_seconds'} for e in events]


def preflight():
    runtime();s=specification();binding=sources();baseline=baseline_inputs();started=time.perf_counter()
    folder=TECH/time.strftime('%Y%m%d_%H%M%S');folder.mkdir(parents=True,exist_ok=False)
    existed=RUN.exists();t=s['technical'];task=folder/'tasks/B2'
    result=subprocess.run([sys.executable,'-m','pytest','tests/test_r5c1_ul_power075_v1.py','-q',
        '--junitxml='+str(folder/'unit_tests.xml'),'--basetemp='+str(ROOT/'tmp/ul_power075_pytest_private'/folder.name),
        '-o','cache_dir='+str(ROOT/'tmp/ul_power075_pytest_private/cache')],cwd=ROOT,capture_output=True,text=True)
    (folder/'unit_tests.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:raise AssertionError('tests failed; see unit_tests.log')
    fresh=build('B2',s['policy_root'])
    original=read(ROOT/'results/revision_round2/r5c1_proposed_only_v4_20k_20261022/tasks/B2/training_snapshot.json')['initial_weights']
    assert frozen_weights(fresh)==original;del fresh
    engine=build('B2',t['policy_root']);initialize_tracking(engine);initial=frozen_weights(engine)
    engine.start(t['train_seeds'][0],split='ul_power075_technical')
    save(task/'active',engine,1,binding);milestone(task,0)
    small=copy.deepcopy(s);small['evaluation'].update(seed=t['validation_seed'],score_slots=64)
    validation(engine,task,small)
    pending_resume=False;replay_checks=0;begin=time.perf_counter()
    while engine.controlled<5000:
        old=list(engine.pending);training_step(engine);check_power(engine)
        if engine.controlled in [1004,1040,5000] and engine.t>engine.passive:
            check_replay(engine,old,engine.t==engine.slots);replay_checks+=1
        if engine.controlled==1040 and not pending_resume:
            save(folder/'pending',engine,1,binding);restored,_=load(folder/'pending')
            left=[training_step(engine) for _ in range(16)];right=[training_step(restored) for _ in range(16)]
            assert tree_hash(clean(left))==tree_hash(clean(right)) and state_hash(engine)==state_hash(restored)
            del restored
            a,_=load(folder/'pending');b,_=load(folder/'pending');at=b.t
            b.env.bundle.arrays['occupancy'][at:]=1-b.env.bundle.arrays['occupancy'][at:]
            b.env.bundle.arrays['gain_bs_true'][at:]*=1.7;b.env.bundle.arrays['gain_pu_true'][at:]*=1.3
            ea=a.step();eb=b.step()
            assert tree_hash(a.last_proposals)==tree_hash(b.last_proposals)
            np.testing.assert_array_equal(ea['transmitted'],eb['transmitted'])
            np.testing.assert_array_equal(ea['proposal_mw'],eb['proposal_mw'])
            del a,b;pending_resume=True
        if engine.controlled and engine.controlled%1000==0 and engine.t>engine.passive:
            print(f'PREFLIGHT B2 {engine.controlled}/5000',flush=True)
    seconds=time.perf_counter()-begin
    assert engine.t==engine.slots==5200 and all(p is None for p in engine.pending)
    assert engine.agents.members[0].updates==1001 and len(engine.agents.members[0].core.replay)==50000
    assert frozen_weights(engine)!=initial
    assert all(torch.isfinite(p).all() for m in [engine.agents.members[0].core.q_net,engine.agents.members[0].core.target_net] for p in m.parameters())
    engine.preview['episodes'].append(dict(seed=engine.physical_seed,controlled_end=5000,physical_hash=engine.physical_hash,counters=engine.total.export()))
    save(task/'active',engine,2,binding);snapshot(engine,task);milestone(task,5000);milestone(task,5000)
    before=state_hash(engine);validation(engine,task,small);assert state_hash(engine)==before
    report=render(folder,technical=True)
    restored,_=load(task/'active')
    engine.start(t['train_seeds'][1],split='ul_power075_reset');restored.start(t['train_seeds'][1],split='ul_power075_reset')
    left=[training_step(engine) for _ in range(216)];right=[training_step(restored) for _ in range(216)]
    assert tree_hash(clean(left))==tree_hash(clean(right)) and state_hash(engine)==state_hash(restored)
    save(task/'active',engine,3,binding);snapshot(engine,task)
    assert baseline==baseline_inputs() and RUN.exists()==existed;verify_manifest(binding)
    resources=check_resources(folder)
    receipt=dict(passed=True,unit_tests=3,actual_controlled_training=5000,DDQN_updates_at5k=1001,
        controlled_after_reset_probe=5016,replay_current_next_mask_checks=replay_checks,terminal_idle_only_mask=True,
        fresh_v4_initial_weights_equal=True,recipe_same_only_power_changed=True,pending_next16_exact=True,reset_next216_exact=True,
        hidden_truth_requests_and_grants_unchanged=True,validation_parent_unchanged=True,reporting_smoke=report,
        physical_training_steps_including_probes=5650,validation_physical_slots=1128,total_physical_steps=6778,
        step_seconds_for_5k_including_probes=seconds,wall_seconds=time.perf_counter()-started,resources=resources,
        manual_training_started=False,endpoint_opened=False,baseline_files_unchanged=len(baseline))
    write(folder/'receipt.json',receipt)
    evidence=[folder/'receipt.json',folder/'unit_tests.log',folder/'unit_tests.xml',task/'training_snapshot.json']
    for d in [folder/'pending',task/'active',task/'milestones/s0',task/'milestones/s5000']:
        m=read(d/'commit.json');evidence.extend([d/'commit.json',d/m['payload'],d/m['ledger']])
    evidence+=list((task/'validation').glob('s*/*.json'))+list((folder/'reports').glob('*'))
    proof=dict(passed=True,sources=binding,baseline_inputs=baseline,evidence={p.relative_to(ROOT).as_posix():sha(p) for p in evidence},
        technical_root=str(folder),receipt=receipt,manual_run_started=False,endpoint_test_opened=False)
    write(PROOF,proof)
    return dict(passed=True,technical_root=str(folder),receipt=receipt)
