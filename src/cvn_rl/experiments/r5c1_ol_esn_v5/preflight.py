"""Isolated real update/restart/causal checks before the new OL stream."""
import copy
import gc
import subprocess
import sys
import time
import numpy as np
from ..r5c1_framework_v1.protocol import ROOT,read,sha,runtime,tree_hash
from ..r5c1_framework_v1.runner import writer
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v1.checkpoint import load
from ..r5c1_framework_v1.cost import check_resources
from ..r5c1_framework_v3.runner import initialize_tracking,training_step,commit
from ..r5c1_framework_v3.preflight import finite
from ..r5c1_framework_v4.preflight import fingerprint
from ..r5c1_framework_v4.runner import retain_milestone
from .protocol import TECH_ROOT,PROOF,RUN_ROOT,PARENT,specification,sources,reference_inputs,write
from .engine import build,frozen_weights,state_hash
from .runner import snapshot,ensure_validation


def replay_check(engine,previous,terminal=False):
    data=list(engine.agents.members[0].core.replay.data)
    recent=data[-20:-10] if terminal else data[-10:]
    assert len(recent)==10
    for tr in recent:
        v=int(round(float(tr.state[54])*10-.5));p=previous[v]
        np.testing.assert_array_equal(tr.state,p.context.observation)
        np.testing.assert_array_equal(tr.next_state,engine.last_contexts[v].observation)
        np.testing.assert_array_equal(tr.action_mask,p.context.mask)
        np.testing.assert_array_equal(tr.next_action_mask,engine.last_contexts[v].mask)
        assert tr.state.shape==tr.next_state.shape==(205,) and tr.action_mask[tr.action]
    if terminal:
        assert all(t.done and t.next_action_mask.sum()==1 and t.next_action_mask[0] for t in data[-10:])


def preflight():
    runtime();s=specification();binding=sources();refs=reference_inputs()
    if RUN_ROOT.exists():raise ValueError('technical preflight must precede the new stream')
    old=dict(fingerprint(PARENT),**fingerprint(ROOT/'results/revision_round2/r5c1_minimal_continuous_v3_20261022'))
    folder=TECH_ROOT/time.strftime('%Y%m%d_%H%M%S');folder.mkdir(parents=True,exist_ok=False)
    task=folder/'tasks/A2';started=time.perf_counter()
    with writer(TECH_ROOT):
        try:
            write(folder/'protocol.json',{'sources':binding,'references':refs,'technical_root':66249211,
                'train_seeds':[66249001,66249002],'validation_seed':66249101,
                'technical_controlled':1200,'validation_score_slots':64,'endpoint_tests_opened':False})
            scratch=ROOT/'tmp/r5c1_ol_esn_v5_pytest_private'/folder.name;scratch.parent.mkdir(parents=True,exist_ok=True)
            test=subprocess.run([sys.executable,'-m','pytest','tests/test_r5c1_ol_esn_v5.py','-q',
                f'--junitxml={folder/"tests.xml"}',f'--basetemp={scratch}','-o',f'cache_dir={scratch.parent/"cache"}'],
                cwd=ROOT,capture_output=True,text=True)
            (folder/'tests.log').write_text(test.stdout+test.stderr,encoding='utf-8')
            if test.returncode:raise AssertionError('ESN unit tests failed; see retained tests.log')
            engine=build(66249211,s);initialize_tracking(engine);initial=frozen_weights(engine)
            engine.start(66249001,1400,200,split='v5_technical')
            fixed=tree_hash([engine.agents.members[0].core.win,engine.agents.members[0].core.wres])
            checked=0;probe=False
            while engine.controlled<1200:
                previous=list(engine.pending);training_step(engine)
                if engine.controlled in [1004,1040,1200]:replay_check(engine,previous,engine.t==engine.slots);checked+=1
                if engine.controlled==1040 and not probe:
                    commit(engine,task,binding,folder,'technical_pending')
                    restored,_=load(task/'active')
                    a=[training_step(engine) for _ in range(16)];b=[training_step(restored) for _ in range(16)]
                    assert tree_hash(a)==tree_hash(b) and state_hash(engine)==state_hash(restored)
                    del restored;gc.collect()
                    left,_=load(task/'active');right,_=load(task/'active');t=right.t;arrays=right.env.bundle.arrays
                    arrays['occupancy'][t:]=1-arrays['occupancy'][t:]
                    arrays['gain_bs_true'][t:]*=1.7;arrays['gain_pu_true'][t:]*=1.3
                    left.step();right.step()
                    assert tree_hash(left.last_proposals)==tree_hash(right.last_proposals)
                    np.testing.assert_array_equal(left.agents.members[0].core.reservoir_states,right.agents.members[0].core.reservoir_states)
                    del left,right;gc.collect();probe=True
            a=engine.agents.members[0]
            assert a.updates==51 and engine.controlled==1200 and engine.t==engine.slots
            assert a.encoder_calls==12000 and all(p is None for p in engine.pending)
            assert tree_hash([a.core.win,a.core.wres])==fixed and frozen_weights(engine)!=initial
            assert all(np.isfinite(x).all() for x in [a.core.win,a.core.wres,a.core.reservoir_states])
            finite(engine);snapshot(engine,task);commit(engine,task,binding,folder,'technical_terminal')
            retain_milestone(task,1200);retain_milestone(task,1200)
            before=state_hash(engine);ensure_validation(engine,task,{'seed':66249101,'score_slots':64})
            assert state_hash(engine)==before
            restored,_=load(task/'active')
            engine.start(66249002,1400,200,split='v5_technical');restored.start(66249002,1400,200,split='v5_technical')
            assert engine.agents.members[0].encoder_calls==0 and not engine.agents.members[0].core.reservoir_states.any()
            a=[training_step(engine) for _ in range(216)];b=[training_step(restored) for _ in range(216)]
            assert tree_hash(a)==tree_hash(b) and state_hash(engine)==state_hash(restored)
            del restored;gc.collect();commit(engine,task,binding,folder,'technical_reset_1216');snapshot(engine,task)
            receipt={'passed':True,'updates_at1200':51,'encoded_dimension':205,'raw_dimension':77,
                'replay_context_checks':checked,'terminal_checked':True,'fixed_ESN_matrices_unchanged':True,
                'pending_restore_next16_exact':True,'reset_restore_next216_exact':True,
                'hidden_current_future_truth_proposals_unchanged':True,'evaluation_parent_complete_state_unchanged':True,
                'new_training_physical_steps_including_duplicate_probes':1850,
                'technical_evaluation_physical_slots':564,'endpoint_tests_opened':False,'resources':check_resources(folder)}
            write(folder/'technical_receipt.json',receipt)
            evidence_paths=[folder/'protocol.json',folder/'tests.xml',folder/'tests.log',folder/'technical_receipt.json',task/'training_snapshot.json']
            for cp in [task/'active',*sorted((task/'milestones').iterdir())]:
                m=read(cp/'commit.json');evidence_paths += [cp/'commit.json',cp/m['payload'],cp/m['ledger']]
            evidence_paths+=list((task/'validation').glob('s*/*.json'))+list((task/'checkpoint_receipts').glob('*.json'))
            evidence={p.relative_to(ROOT).as_posix():sha(p) for p in evidence_paths}
            verify_manifest(binding);verify_manifest(refs)
            assert old==dict(fingerprint(PARENT),**fingerprint(ROOT/'results/revision_round2/r5c1_minimal_continuous_v3_20261022'))
            assert not RUN_ROOT.exists()
            proof={'passed':True,'sources':binding,'references':refs,'evidence_scope':'explicit_persistent_only',
                'evidence':evidence,'technical_folder':str(folder),'receipt':receipt,
                'wall_seconds':time.perf_counter()-started,'run_root_created':False}
            write(folder/'acceptance.json',proof);write(PROOF,proof)
            return {k:v for k,v in proof.items() if k not in ['sources','references','evidence']}
        except BaseException as exc:
            write(folder/'failure.json',{'type':type(exc).__name__,'message':str(exc)})
            raise
