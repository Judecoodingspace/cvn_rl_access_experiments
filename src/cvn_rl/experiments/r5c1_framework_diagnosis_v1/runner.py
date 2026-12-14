"""Bounded interventions on training traces, with the completed runs read-only."""
from collections import deque
import copy
import gc
import time
from pathlib import Path
import numpy as np
import torch
from cvn_rl.simulation.revision_physics import rate_mbps
from ..r5c1_framework_v1.protocol import ROOT, DOC, read, write, sha, runtime, tree_hash
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v1.checkpoint import load
from ..r5c1_framework_v1.metrics import independent_reduce, pool
from ..r5c1_framework_v3.engine import Engine, frozen_weights, audit_event
from .controls import candidate_mask, service_proxy

RUN = ROOT / 'results/revision_round2/r5c1_minimal_continuous_v3_to30k_20261022'
PARENT = ROOT / 'results/revision_round2/r5c1_minimal_continuous_v3_20261022'
OUT = ROOT / 'reports/revision_round2/r5c1_targeted_diagnosis_v1_20261022'
SPEC = DOC / 'design/targeted_diagnosis_v1_20261022.json'


def fingerprint(folder):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file()}


def statistics(a):
    a = np.asarray(a, float)
    return None if not a.size else {'n': int(a.size), 'mean': float(a.mean()),
        **dict(zip(['p10', 'median', 'p90', 'p95', 'p99', 'max'], map(float, np.quantile(a, [.1,.5,.9,.95,.99,1]))))}


class DiagnosticEngine(Engine):
    def decision_context(self, view, vehicle, free, position):
        ctx = super().decision_context(view, vehicle, free, position)
        self.original_contexts[vehicle] = ctx
        if self.intervention:
            c = self.diagnostic_spec['candidate']
            return candidate_mask(ctx, self.panel, self.cqi_reference, self.bandwidth,
                                  c['OL_private_shortlist_keep'], c['UL_relative_service_floor'],
                                  self.recipe['B2']['UL_eta'])
        return ctx


def clone_for_diagnosis(parent, seed, intervention, spec):
    # Drop training-only buffers BEFORE deepcopy; no policy/network is shared.
    thin = copy.copy(parent.agents); thin.members = []
    for old in parent.agents.members:
        a = copy.copy(old)
        if parent.row in ['A2', 'B2']:
            a.core = copy.copy(old.core)
            a.core.replay = copy.copy(old.core.replay)
            a.core.replay.data = deque()
            a.core.optimizer = None
        elif parent.row == 'B1':
            a.raw = deque(); a.replay = deque()
            a.actor_optimizer = a.critic_optimizer = a.har_optimizer = None
        else:
            a.windows = deque(maxlen=2048); a.history = deque(maxlen=11)
        thin.members.append(a)
    clone = DiagnosticEngine.__new__(DiagnosticEngine)
    clone.__dict__.update(parent.__dict__)
    clone.agents = thin.evaluation_clone(seed, parent.controlled)
    clone.guide = copy.deepcopy(parent.guide)
    clone.training = False; clone.costs = {}; clone.signal_requirements = {}
    clone.har_remaining = clone.har_target = 0; clone.env = None
    clone.original_contexts = [None]*10; clone.intervention = intervention
    clone.diagnostic_spec = spec
    clone.bandwidth = np.resize(np.asarray(parent.entry['physics']['bandwidth_mhz']), 10)
    assert clone.policy_hash() == parent.policy_hash()
    if parent.row in ['A2', 'B2']:
        assert all(p.data_ptr() != q.data_ptr() for p, q in zip(
            parent.agents.members[0].core.q_net.parameters(), clone.agents.members[0].core.q_net.parameters()))
    clone.start(seed, spec['generation_slots'], spec['passive_slots'], spec['score_start'], 'v3_preview_train')
    return clone


def records_for_step(engine, event):
    """Truth is accessed here AFTER execution, for diagnosis only."""
    a = engine.env.bundle.arrays; t = engine.t-1; out = []
    for v, (ctx, proposal) in enumerate(zip(engine.last_contexts, engine.last_proposals)):
        original = engine.original_contexts[v]
        score = service_proxy(ctx.observation, engine.cqi_reference, engine.bandwidth, engine.panel,
                              engine.recipe['B2']['UL_eta']) if engine.row in ['A2','B2'] else np.zeros(10)
        best = float(score[original.local_mask[1:]].max()) if original.local_mask[1:].any() else 0.
        m = proposal.channel; selected = m >= 0; power = event['executed_mw'][v]
        actual_ratio = power*a['gain_pu_true'][t,v,m]/a['pu_tolerance_mw'][t,m] if selected else 0.
        estimated_ratio = power*a['gain_pu_estimated'][t,v,m]/a['pu_tolerance_mw'][t,m] if selected else 0.
        busy = bool(a['occupancy'][t,m]) if selected else False
        capacity = 1000*float(rate_mbps(a['gain_bs_true'][t,v,m], power, a['bandwidth_mhz'][t,m],
                    a['noise_mw'][t,m], a['pu_to_vt_interference_mw'][t,v,m] if busy and engine.panel == 'B' else 0.)) if power > 0 and not (busy and engine.panel=='A') else 0.
        qmargin = 0.
        if engine.row in ['A2','B2']:
            with torch.no_grad():
                q = engine.agents.members[0].core.q_net(torch.tensor(ctx.observation.copy())[None])[0].numpy()
            qmargin = float(q[proposal.action]-q[0])
        out.append([t,v,m,int(event['attempted'][v]),int(event['transmitted'][v]),int(event['contention_lost'][v]),
                    event['served_bits'][v],power,int(busy),actual_ratio,estimated_ratio,
                    (score[m]/best if selected and best > 0 else 0.),
                    (score[m] if selected else 0.),best,
                    (ctx.observation[10+m] if selected and engine.row in ['A2','B2'] else -1.),
                    (ctx.cap_mw[m] if selected else 0.),
                    int(original.local_mask[1:].sum()),int(ctx.local_mask[1:].sum()),capacity,qmargin])
    return out


COLUMNS = ['t','vehicle','channel','attempt','tx','contention_lost','served_bits','power_mw','selected_busy',
           'true_interference_over_tolerance','estimated_interference_over_tolerance','relative_service_proxy',
           'selected_service_proxy_mbps','best_service_proxy_mbps','selected_idle_prior','selected_cap_mw',
           'original_legal_channels','candidate_legal_channels','physical_capacity_bits','selected_Q_minus_idle_Q']


def summarize_detail(d):
    tx = d[:,4] > 0; busy = tx & (d[:,8] > 0); active = d[:,3] > 0
    return {'transmitted': int(tx.sum()), 'busy_transmitted': int(busy.sum()),
            'violating_busy_transmissions': int((busy & (d[:,9] > 1)).sum()),
            'true_ratio_busy': statistics(d[busy,9]), 'estimated_ratio_busy': statistics(d[busy,10]),
            'relative_service_proxy_tx': statistics(d[tx,11]), 'bits_per_tx': statistics(d[tx,6]),
            'bits_per_busy_tx': statistics(d[busy,6]), 'bits_per_idle_tx': statistics(d[tx & ~busy,6]),
            'power_mw_tx': statistics(d[tx,7]), 'selected_idle_prior': statistics(d[active,14]),
            'zero_service_tx_fraction': float((d[tx,6] < 1).mean()) if tx.any() else None,
            'low_proxy_tx_fraction': float((d[tx,11] < .5).mean()) if tx.any() else None,
            'channel_histogram': np.bincount(d[active,2].astype(int), minlength=10).tolist()}


def run_case(parent, name, seed, spec):
    start = time.perf_counter()
    engine = clone_for_diagnosis(parent, seed, name == 'candidate_30', spec)
    # The sixth seed is known training data at 30k, but is still the next
    # episode for the diagnostic 25k policy. Use the complete trace registry.
    registry = read(RUN/'tasks'/parent.row/'training_snapshot.json')['episodes']
    expected = next(e['physical_hash'] for e in registry if e['seed'] == seed)
    assert engine.physical_hash == expected
    before = frozen_weights(engine); q_before = tree_hash([m.table for m in engine.agents.members]) if parent.row=='A1' else None
    events, detail = [], []
    while engine.t < spec['execute_slots']:
        event = engine.step(); audit_event(engine, event)
        if engine.t-1 >= spec['score_start']:
            events.append(event); detail.extend(records_for_step(engine, event))
    score = engine.scored.export()
    independent = independent_reduce(events, score['queue_start'])
    assert independent['counts'] == score['counts']
    assert np.isclose(independent['served_bits'], score['served_bits'])
    assert engine.controlled == parent.controlled and not engine.har_remaining
    if parent.row == 'A1':
        assert tree_hash([m.table for m in engine.agents.members]) == q_before
    else:
        assert frozen_weights(engine) == before
    assert engine.signal_requirements.get('current_noisy_sensing_bits',0) == (130000 if engine.panel=='A' else 0)
    detail = np.asarray(detail, float)
    receipt = {'row': parent.row, 'case': name, 'seed': seed, 'controlled': parent.controlled,
               'kind': 'in_sample_training_condition_frozen_policy_intervention',
               'physical_hash': engine.physical_hash, 'control_cap_hash': engine.control_cap_hash,
               'score': score, 'detail': summarize_detail(detail), 'RL_updates': 0,
               'native_online_predictor_allowed': parent.row == 'A1',
               'online_predictor_updates': sum(m.online_updates for m in engine.agents.members)-sum(m.online_updates for m in parent.agents.members) if parent.row=='A1' else 0,
               'seconds': time.perf_counter()-start, 'weights_before': before, 'weights_after': frozen_weights(engine)}
    key = f'{parent.row}_{name}_{seed}'
    np.savez_compressed(OUT / f'{key}_events.npz', data=detail, columns=np.array(COLUMNS))
    write(OUT / f'{key}.json', receipt)
    print(f'{key}: G={score["goodput_mbps_per_VT"]:.4f}, PU={100*score["PU_active_risk"]:.3f}%, {receipt["seconds"]:.1f}s', flush=True)
    return receipt


def main():
    runtime(); OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'complete.json').exists():
        raise ValueError('completed diagnosis exists; inspect it instead of rerunning')
    spec = read(SPEC); assert spec['rollouts'] == 14
    source = read(RUN/'run_manifest.json')['sources']; verify_manifest(source)
    files = list(Path(__file__).parent.glob('*.py')) + [SPEC, ROOT/'tests/test_r5c1_targeted_diagnosis.py', ROOT/'scripts/diagnose_r5c1_targeted_v1_20261022.py']
    source = dict(source, **{p.relative_to(ROOT).as_posix(): sha(p) for p in files})
    before = dict(fingerprint(PARENT), **fingerprint(RUN))
    resume = read(OUT/'partial_resume.json') if (OUT/'partial_resume.json').exists() else None
    if resume:
        verify_manifest(resume['completed_artifacts'])
        old = read(ROOT/resume['old_manifest_path'])
        assert sha(ROOT/resume['old_manifest_path']) == resume['old_manifest_sha256']
        assert sha(ROOT/resume['old_runner_path']) == resume['old_runner_sha256']
        runner_rel = Path(__file__).relative_to(ROOT).as_posix()
        assert old['sources'][runner_rel] == resume['old_runner_sha256']
        assert old['spec'] == spec and old['input_files'] == before
        assert {k:v for k,v in old['sources'].items() if k != runner_rel} == {k:v for k,v in source.items() if k != runner_rel}
    write(OUT/'manifest.json', {'spec': spec, 'sources': source, 'input_files': before,
          'status': 'frozen_before_rollouts', 'endpoint_test_opened': False, 'preserved_partial_attempt':resume})
    receipts = []; hash_checks = []
    for row, names in spec['cases'].items():
        for point in ([25000,30000] if row=='B2' else [30000]):
            folder = RUN/'tasks'/row/('milestones/s25000' if point==25000 else 'active')
            print(f'Loading {row} {point}', flush=True)
            engine, meta = load(folder); state = engine.training_hash()
            for name in names:
                if (name=='v3_25') != (point==25000):
                    continue
                for seed in spec['train_seeds']:
                    existing = OUT/f'{row}_{name}_{seed}.json'
                    if existing.exists():
                        assert resume and existing.relative_to(ROOT).as_posix() in resume['completed_artifacts']
                        result = read(existing)
                        assert result['row']==row and result['case']==name and result['seed']==seed and result['controlled']==point
                        receipts.append(result)
                        print(f'Preserved {existing.name}',flush=True)
                    else:
                        receipts.append(run_case(engine,name,seed,spec))
            assert engine.training_hash() == state
            hash_checks.append({'row':row,'controlled':point,'parent_training_state_unchanged':True,
                                'payload_sha256':meta['payload_sha256']})
            del engine; gc.collect()
    assert len(receipts)==14
    for panel in ['A','B']:
        for seed in spec['train_seeds']:
            matched = [r for r in receipts if r['row'][0]==panel and r['seed']==seed]
            assert len({r['physical_hash'] for r in matched})==1
            assert len({r['control_cap_hash'] for r in matched})==1
            assert len({r['score']['counts']['generated'] for r in matched})==1
    verify_manifest(source)
    assert before == dict(fingerprint(PARENT), **fingerprint(RUN))
    summary = {}
    for key in sorted({r['row']+'_'+r['case'] for r in receipts}):
        members = [r for r in receipts if r['row']+'_'+r['case']==key]
        detail = np.concatenate([np.load(OUT/f'{key}_{r["seed"]}_events.npz')['data'] for r in members])
        summary[key] = {'pooled':pool([r['score'] for r in members]), 'detail':summarize_detail(detail)}
    write(OUT/'complete.json', {'passed':True,'rollouts':14,'physical_slots_executed':21000,
          'scored_slots':14000,'training_updates':0,'endpoint_test_opened':False,
          'original_run_files_unchanged':len(before),'parent_state_checks':hash_checks,
          'sources':source,'summary':summary,'receipts':[f'{r["row"]}_{r["case"]}_{r["seed"]}.json' for r in receipts]})
    print('Complete: 14 inference-only rollouts; original checkpoints/results unchanged.', flush=True)
