"""Real training, restart and causal-interface checks on isolated technical seeds."""
import copy
import gc
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from ..r5c1_framework_v1.protocol import ROOT,read,sha,runtime,tree_hash
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v1.runner import writer
from ..r5c1_framework_v1.checkpoint import load
from ..r5c1_framework_v1.cost import check_resources
from ..r5c1_framework_v3.runner import initialize_tracking,training_step,snapshot,commit
from ..r5c1_framework_v3.preflight import finite
from ..r5c1_framework_v3.engine import build as build_v3
from .protocol import SPEC,PLAN,TECH_ROOT,PROOF,RUN_ROOT,ROWS,PARENT,specification,sources,baseline_inputs,write
from .engine import build,frozen_weights,state_hash
from .runner import ensure_validation,retain_milestone,inherit_baselines
from .reporting import render


def fingerprint(folder):
    return {p.relative_to(ROOT).as_posix():sha(p) for p in folder.rglob('*') if p.is_file()}


def check_replay(engine,old_pending,terminal=False):
    data=list(engine.agents.members[0].core.replay.data)
    recent=data[-20:-10] if terminal else data[-10:]
    assert len(recent)==10
    for tr in recent:
        v=int(round(float(tr.state[54])*10-.5));old=old_pending[v]
        assert old is not None and np.array_equal(tr.action_mask,old.context.mask)
        assert np.array_equal(tr.next_action_mask,engine.last_contexts[v].mask)
        assert tr.action_mask[tr.action]
    if terminal:
        assert all(tr.done and tr.next_action_mask[0] and tr.next_action_mask.sum()==1 for tr in data[-10:])


def preflight():
    runtime();s=specification();binding=sources();baseline=baseline_inputs()
    if RUN_ROOT.exists():raise ValueError('preparation preflight must precede the manual v4 run')
    original=dict(fingerprint(PARENT),**fingerprint(ROOT/'results/revision_round2/r5c1_minimal_continuous_v3_to30k_20261022'))
    folder=TECH_ROOT/time.strftime('%Y%m%d_%H%M%S');folder.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();receipts=[];validation=copy.deepcopy(s)
    validation['evaluation']={'seed':66239101,'score_slots':64}
    with writer(TECH_ROOT):
        try:
            write(folder/'protocol.json',{'sources':binding,'baseline_inputs':baseline,'purpose':'technical_only',
                'technical_policy_root':66239211,'technical_train_seeds':[66239001,66239002],
                'technical_validation_seed':66239101,'technical_score_slots':64,
                'controlled_training_per_row':5000,'endpoint_tests_opened':False,'manual_run_root_created':False})
            scratch=ROOT/'tmp/r5c1_v4_pytest_private'/folder.name
            scratch.parent.mkdir(parents=True,exist_ok=True)
            result=subprocess.run([sys.executable,'-m','pytest','tests/test_r5c1_v4.py','-q',
                f'--junitxml={folder/"unit_tests.xml"}',f'--basetemp={scratch}',
                '-o',f'cache_dir={scratch.parent/"cache"}'],cwd=ROOT,capture_output=True,text=True)
            (folder/'unit_tests.log').write_text(result.stdout+result.stderr,encoding='utf-8')
            if result.returncode:raise AssertionError('v4 tests failed; see unit_tests.log')
            for row in ROWS:
                task=folder/'tasks'/row
                fresh=build(row,s['policy_root'],s)
                expected=read(PARENT/'tasks'/row/'training_snapshot.json')['initial_weights']
                assert frozen_weights(fresh)==expected
                del fresh;gc.collect()
                engine=build(row,66239211,s);reference=build_v3(row,66239211,{'recipe':s['recipe']})
                assert frozen_weights(engine)==frozen_weights(reference)
                assert engine.policy_hash()!=reference.policy_hash()
                del reference;gc.collect();initialize_tracking(engine)
                initial=frozen_weights(engine);engine.start(66239001,split='v4_technical')
                commit(engine,task,binding,folder,'technical_initial');retain_milestone(task,0)
                ensure_validation(engine,task,validation)
                step_seconds0=engine.preview['slot_wall_seconds'];mid_exact=False;replay_checks=0
                while engine.controlled<5000:
                    old=list(engine.pending);event=training_step(engine)
                    if engine.controlled in [1004,1040,5000] and engine.t>engine.passive:
                        check_replay(engine,old,engine.t==engine.slots);replay_checks+=1
                    if engine.controlled==1040 and not mid_exact:
                        commit(engine,task,binding,folder,'technical_pending_transition')
                        restored,_=load(task/'active')
                        left=[training_step(engine) for _ in range(16)];right=[training_step(restored) for _ in range(16)]
                        assert tree_hash(left)==tree_hash(right) and state_hash(engine)==state_hash(restored)
                        del restored;gc.collect()
                        a,_=load(task/'active');b,_=load(task/'active');t=b.t;arrays=b.env.bundle.arrays
                        arrays['occupancy'][t:]=1-arrays['occupancy'][t:]
                        arrays['gain_bs_true'][t:]*=1.7;arrays['gain_pu_true'][t:]*=1.3
                        if row=='B2':arrays['sensing_idle'][t:]=1-arrays['sensing_idle'][t:]
                        a.step();b.step()
                        assert tree_hash(a.last_proposals)==tree_hash(b.last_proposals)
                        del a,b;gc.collect();mid_exact=True
                    if engine.controlled and engine.controlled%1000==0 and engine.t>engine.passive:
                        print(f'PREFLIGHT {row}: {engine.controlled}/5000',flush=True)
                train_seconds=engine.preview['slot_wall_seconds']-step_seconds0
                assert engine.t==engine.slots and all(p is None for p in engine.pending)
                engine.preview['episodes'].append({'seed':engine.physical_seed,'controlled_end':5000,
                    'physical_hash':engine.physical_hash,'control_cap_hash':engine.control_cap_hash,'counters':engine.total.export()})
                assert frozen_weights(engine)!=initial and engine.agents.members[0].updates==1001
                finite(engine);snapshot(engine,task);commit(engine,task,binding,folder,'technical_5k_boundary')
                retain_milestone(task,5000);retain_milestone(task,5000)
                before=state_hash(engine);ensure_validation(engine,task,validation);assert state_hash(engine)==before
                restored,_=load(task/'active')
                engine.start(66239002,split='v4_technical');restored.start(66239002,split='v4_technical')
                left=[training_step(engine) for _ in range(216)];right=[training_step(restored) for _ in range(216)]
                assert tree_hash(left)==tree_hash(right) and state_hash(engine)==state_hash(restored)
                del restored;gc.collect()
                # Return the retained technical active pointer to the actually verified next-episode state.
                commit(engine,task,binding,folder,'technical_reset_and_5016');snapshot(engine,task)
                receipt={'row':row,'actual_training_updates_at_5k':1001,'controlled_after_reset_probe':5016,
                    'fresh_registered_initialization_verified':True,'v3_initial_weights_equal_but_method_identity_differs':True,
                    'pending_checkpoint_next_16_slots_exact':mid_exact,'episode_reset_next_216_slots_exact':True,
                    'current_and_next_replay_masks_checked':replay_checks,'terminal_mask_verified':True,
                    'hidden_current_future_truth_proposals_unchanged':True,'UL_current_sensing_not_used':row=='B2',
                    'validation_parent_state_unchanged':True,'one_5200_slot_training_seconds':train_seconds,
                    'resources':check_resources(folder)}
                receipts.append(receipt);write(task/'technical_receipt.json',receipt)
                print(f'PREFLIGHT {row}: PASS; real 5k training {train_seconds:.1f}s',flush=True)
                del engine;gc.collect()
            # Exercise immutable baseline copying and conflict protection under separate technical output.
            inherit_baselines(folder/'baseline_copy_probe')
            plot=render(folder,technical=True)
            vals=[read(p) for p in (folder/'tasks').glob('*/validation/s*/*.json')]
            for k in [0,5000]:assert len({v['physical_hash'] for v in vals if v['checkpoint']==k})==1
            paths=[folder/'protocol.json',folder/'unit_tests.log',folder/'unit_tests.xml']
            for row in ROWS:
                task=folder/'tasks'/row
                paths += [task/'technical_receipt.json',task/'training_snapshot.json',task/'active/commit.json']
                m=read(task/'active/commit.json');paths += [task/'active'/m['payload'],task/'active'/m['ledger']]
                paths += list((task/'checkpoint_receipts').glob('*.json'))+list((task/'validation').glob('s*/*.json'))
                for milestone in (task/'milestones').iterdir():
                    m=read(milestone/'commit.json');paths += [milestone/'commit.json',milestone/m['payload'],milestone/m['ledger']]
            paths += list((folder/'reports').glob('*'))
            # Only explicit retained artifacts; pytest's private scratch is never bound.
            evidence={p.relative_to(ROOT).as_posix():sha(p) for p in paths if p.is_file()}
            verify_manifest(binding);verify_manifest(baseline)
            assert original==dict(fingerprint(PARENT),**fingerprint(ROOT/'results/revision_round2/r5c1_minimal_continuous_v3_to30k_20261022'))
            assert not RUN_ROOT.exists()
            estimate=sum(r['one_5200_slot_training_seconds'] for r in receipts)*4
            eval_seconds=sum(read(p)['wall_seconds'] for p in (folder/'tasks').glob('*/validation/s*/*.json'))
            proof={'schema':'r5c1_v4_preflight','passed':True,'sources':binding,'baseline_inputs':baseline,
                'evidence_scope':'persistent_only_v1','evidence':evidence,'technical_root':str(folder),'receipts':receipts,
                'manual_run_started':False,'manual_root_created':False,'endpoint_tests_opened':False,
                'technical_physical_training_steps_including_probes':11300,
                'technical_validation_physical_steps':2256,'wall_seconds':time.perf_counter()-start,
                'projected_40k_training_step_seconds':estimate,
                'short_validation_seconds_measured_total':eval_seconds,'resources':check_resources(folder),'plots':plot}
            write(folder/'acceptance.json',proof);write(PROOF,proof)
            return {k:v for k,v in proof.items() if k not in ['sources','baseline_inputs','evidence','receipts']}
        except BaseException as exc:
            write(folder/'failure.json',{'type':type(exc).__name__,'message':str(exc)})
            raise
