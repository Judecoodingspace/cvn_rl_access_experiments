"""Real technical training with separate seeds; never initializes the manual run."""
import copy
import gc
from pathlib import Path
import time
import numpy as np
import torch
from ..r5c1_framework_v1.protocol import read, sha, runtime, tree_hash
from ..r5c1_framework_v1.checkpoint import load
from ..r5c1_framework_v1.cost import check_resources
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v1.runner import writer
from ..r5c1_framework_mve_v1.reporting import validate_score
from ..r5c1_framework_v2_candidate.protection import robust_cap, busy_posterior, physical_mask, deterministic_ul_power
from .protocol import SPEC, TECH_ROOT, RUN_ROOT, PROOF, ROWS, specification, sources, write
from .engine import build, evaluate, frozen_weights
from .runner import initialize_tracking, training_step, commit, snapshot, ensure_validation
from .reporting import render


def state_hash(engine):
    state = engine.__getstate__()
    state['costs'] = {}
    state['preview'] = dict(state['preview']); state['preview']['slot_wall_seconds'] = 0.
    if state['env'] is not None: state['env'].last_control_seconds = 0.
    return tree_hash(state)


def finite(engine):
    for a in engine.agents.members:
        modules = [a.model] if engine.row == 'A1' else [a.har, a.actor, a.critic, a.target_actor, a.target_critic] if engine.row == 'B1' else [a.core.q_net, a.core.target_net]
        assert all(bool(torch.isfinite(p).all()) for m in modules for p in m.parameters())


def mechanism_checks():
    cap = robust_cap(np.array([0., .01, .2, 1.]), 2.)
    assert np.allclose(cap, [0, .005, .1, .5])
    mask = physical_mask('B', np.zeros(10), np.full(10, .001), np.ones(10, bool), True)
    assert mask.sum() == 11
    assert physical_mask('B', np.ones(10), np.ones(10), np.zeros(10, bool), True).sum() == 1
    assert np.allclose(busy_posterior(np.array([.8, .2]), np.ones(2)), [1/37, 4/13])
    assert np.allclose(deterministic_ul_power(np.ones(2), np.array([0., 1.])), [.25, 1.])


def preflight():
    runtime(); spec = specification(); binding = sources(); mechanism_checks()
    folder = TECH_ROOT / time.strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True, exist_ok=False)
    manual_existed = (RUN_ROOT / 'run_manifest.json').exists()
    receipts = []; started = time.perf_counter()
    with writer(TECH_ROOT):
        write(folder / 'protocol.json', {'sources': binding, 'spec_sha256': sha(SPEC),
              'purpose': 'technical_only', 'policy_root': 66229211, 'train_seeds': [66229001, 66229002],
              'validation_seed': 66229101, 'validation_score': 1000, 'new_manual_RL_weights_used': False,
              'controlled_targets': {'A1': 5200, 'A2': 5200, 'B1': 10000, 'B2': 5200}})
        for row in ROWS:
            target = 10000 if row == 'B1' else 5200
            task = folder / 'tasks' / row
            engine = build(row, 66229211, spec); initialize_tracking(engine)
            initial_weights = frozen_weights(engine); lowcap_requests = 0; mid_har_exact = None
            engine.start(66229001, split='v3_technical_preflight')
            while engine.controlled < target or engine.har_remaining:
                if engine.har_remaining:
                    if mid_har_exact is None:
                        engine.drain_har(100)
                        commit(engine, task / 'mid_HAR_probe', binding, folder, 'mid_HAR')
                        restored, _ = load(task / 'mid_HAR_probe/active')
                        engine.drain_har(32); restored.drain_har(32)
                        assert state_hash(engine) == state_hash(restored), 'mid-HAR continuation mismatch'
                        mid_har_exact = True
                        del restored; gc.collect()
                    else:
                        engine.drain_har(1000)
                    continue
                if engine.t == engine.slots:
                    validate_score(engine.total.export())
                    engine.start(66229002, split='v3_technical_preflight')
                event = training_step(engine)
                if engine.panel == 'B':
                    for ctx, p in zip(engine.last_contexts, engine.last_proposals):
                        if ctx is not None and p.channel >= 0 and ctx.cap_mw[p.channel] <= .2:
                            lowcap_requests += 1
                if engine.controlled and engine.controlled % 1000 == 0 and engine.t > engine.passive:
                    print(f'PREFLIGHT {row} controlled={engine.controlled} HAR_remaining={engine.har_remaining}', flush=True)
            finite(engine); validate_score(engine.total.export())
            assert frozen_weights(engine) != initial_weights, 'no actual neural learning occurred'
            assert all(x is None for x in engine.pending) if engine.t == engine.slots else any(x is not None for x in engine.pending)
            if row in ['A2', 'B2']:
                a = engine.agents.members[0]
                assert a.updates > 0 and all(g['lr'] == .0003 for g in a.core.optimizer.param_groups)
                samples = list(a.core.replay.data)[-32:]
                assert all(t.action_mask[t.action] for t in samples)
                assert engine.guide.theta_source == engine.t-1
            elif row == 'A1':
                expected_q_updates = target-(0 if engine.t == engine.slots else 1)
                assert all(a.q_updates == expected_q_updates and a.online_updates > 0 for a in engine.agents.members)
            else:
                assert all(a.har_updates == 1100 and a.ddpg_updates > 0 for a in engine.agents.members)
                assert all(len(a.raw) == 10000 for a in engine.agents.members)
                assert lowcap_requests > 0 and mid_har_exact
                assert all(0 <= tr.proposal.power_mw <= 1 for a in engine.agents.members for tr in list(a.raw)[-100:])
            commit(engine, task, binding, folder, 'technical_full_state')
            snapshot(engine, task)
            if engine.t == engine.slots:
                # Continuation through a real episode reset uses the same registered next technical trace.
                engine.start(66229002+1, split='v3_technical_preflight_recovery')
                for _ in range(200): training_step(engine)
                commit(engine, task, binding, folder, 'technical_next_episode')
            restored, _ = load(task / 'active')
            left = [training_step(engine) for _ in range(16)]
            right = [training_step(restored) for _ in range(16)]
            assert tree_hash(left) == tree_hash(right) and state_hash(engine) == state_hash(restored), 'full continuation differs'
            del restored; gc.collect()
            # Hidden current/future truth may change physical outcomes, but cannot change this slot's proposal.
            left_engine, _ = load(task / 'active'); right_engine, _ = load(task / 'active')
            t = right_engine.t; arrays = right_engine.env.bundle.arrays
            arrays['occupancy'][t:] = ~arrays['occupancy'][t:]
            arrays['gain_bs_true'][t:] *= 1.7; arrays['gain_pu_true'][t:] *= 1.3
            left_engine.step(); right_engine.step()
            assert tree_hash(left_engine.last_proposals) == tree_hash(right_engine.last_proposals), 'hidden-truth leakage'
            del left_engine, right_engine; gc.collect()
            # This also exercises the actual runner's validation publication path, under separate technical seeds.
            technical_spec = copy.deepcopy(spec)
            technical_spec['evaluation']['validation_seeds'] = [66229101]
            technical_spec['evaluation']['validation_score'] = 1000
            before = state_hash(engine)
            ensure_validation(engine, task, technical_spec)
            assert state_hash(engine) == before
            result = read(task / 'validation' / f's{engine.controlled}' / '66229101.json')
            validate_score(result['score'])
            snapshot(engine, task)
            receipt = {'row': row, 'nominal_controlled': target, 'controlled_after_recovery_probe': engine.controlled,
                       'actual_learning': True, 'full_checkpoint_next_16_slots_exact': True,
                       'evaluation_parent_unchanged': True, 'current_future_truth_proposals_unchanged': True,
                       'HAR_midblock_next_32_updates_exact': mid_har_exact,
                       'lowcap_requests_executed': lowcap_requests, 'resources': check_resources(folder)}
            receipts.append(receipt); write(task / 'technical_receipt.json', receipt)
            write(folder / 'progress.json', {'phase': 'row_passed', 'row': row, 'receipts': receipts})
            print(f'PREFLIGHT {row} PASSED', flush=True)
            del engine; gc.collect()
        plot = render(folder, technical=True)
        validate_records = [read(p) for p in (folder / 'tasks').glob('*/validation/s*/*.json')]
        assert len(validate_records) == 4 and len({r['physical_hash'] for r in validate_records}) == 1
        assert len({r['control_cap_hash'] for r in validate_records if r['row'].startswith('B')}) == 1
        verify_manifest(binding)
        assert (RUN_ROOT / 'run_manifest.json').exists() == manual_existed
        result = {'schema': 'r5c1_v3_preflight_acceptance', 'passed': True, 'sources': binding,
                  'spec_sha256': sha(SPEC), 'technical_root': str(folder), 'receipts': receipts,
                  'nominal_training_controlled': 25600, 'nominal_training_physical': 27200,
                  'verification_work_outside_nominal': {'recovery_physical_steps': 128,
                    'B1_recovery_extra_passive_steps': 200,
                    'hidden_truth_probe_physical_steps': 8, 'duplicated_HAR_individual_updates': 32,
                    'validation_physical_steps': 6000},
                  'real_neural_updates_and_two_B1_HAR_boundaries': True,
                  'four_evaluation_physical_traces_paired': True, 'UL_derived_caps_paired': True,
                  'manual_preview_training_started_by_preflight': False,
                  'manual_preview_weights_must_be_fresh': True, 'manual_endpoint_limit': 20000,
                  'final_test_seed_opened': False, 'formal_release': False,
                  'manual_command_ready': True, 'wall_seconds': time.perf_counter()-started,
                  'resources': check_resources(folder), 'plots': plot}
        write(folder / 'acceptance.json', result); write(PROOF, result)
    return result
