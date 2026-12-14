from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cvn_rl.experiments.r5c2_v2.environment import STATE, environment_config
from cvn_rl.experiments.r5c2_v2.physics import generate, load_bundle, save_bundle
from cvn_rl.experiments.r5c2_v2.protocol import ROOT, array_hash, digest, file_hash, read_json, write_json
from cvn_rl.experiments.r5c2_v2.runner import configure_trace, model_for
from .protocol import progress, verify_dependencies

GUIDANCE_FIELDS = ('theta', 'theta_input_cutoff_slot', 'theta_target_slot',
                   'dqi_predicted', 'fresh_dqi', 'dqi_age', 'dqi_source_slot',
                   'dqi_input_cutoff_slot', 'dqi_validity_slots')


def prepare(ctx):
    root, formal_root, p, c = ctx['root'], ctx['formal_root'], ctx['formal'], ctx['config']
    marker = root / 'prepared.json'
    if marker.exists():
        old = read_json(marker)
        if old['config'] != c or old['source_hashes'] != ctx['sources']:
            raise ValueError('existing prepared bundle incompatible; do not overwrite')
        if old['signature'] != digest({k: v for k, v in old.items() if k != 'signature'}):
            raise ValueError('prepared manifest content changed')
        ctx['prepared'] = old
        verify_dependencies(ctx, True)
        return dict(reused=True, signature=old['signature'], traces=len(old['traces']))
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(c['torch_threads'])
    if not torch.cuda.is_available():
        raise RuntimeError('this protocol is calibrated for CUDA; CPU requires a separate config/version')
    predictor, models = model_for(p, 'T00', 'formal')
    condition = p['conditions'][0]
    artifacts = {}
    for path in [formal_root / name for name in ('resolved_protocol.json', 'verification.json',
                 'run_index.json', 'model_index.json', 'data/preprocessing.json')]:
        artifacts[str(path)] = file_hash(path)
    model_path = Path(models['T00']['model_path'])
    for path in (model_path, model_path.with_suffix('.meta.json'), ROOT / p['entry']['prediction']['model_path']):
        artifacts[str(path)] = file_hash(path)
    candidates = []
    rates = []
    for seed in c['train_trace_seeds']:
        path = formal_root / 'data/rl_physical/formal/rl_train' / f'seed_{seed}_slots_30000'
        b = load_bundle(path)
        rates.append(b.arrays['rate_mbps'].reshape(-1))
        candidates.append(dict(trace_id=f'X{seed}', kind='train_continuous', seed=seed, path=str(path)))
        for system in ('C00', 'B00'):
            run = formal_root / 'rl_runs' / f'{system}_s{seed}'
            result = read_json(run / 'result.json')
            if result['train_physical_hash'] != b.physical_hash():
                raise ValueError('original training trace identity differs')
            if file_hash(run / 'policy.pt') != result['policy_hash']:
                raise ValueError('original policy changed')
            for name in ('result.json', 'policy.pt'):
                artifacts[str(run / name)] = file_hash(run / name)
    q95 = float(np.quantile(np.concatenate(rates), c['cq_reference_quantile'], method='linear'))
    del rates
    references = dict(original_t00=float(predictor.meta['r_ref_mbps']), raw_link_q95=q95)
    if q95 <= 0 or not np.isfinite(q95):
        raise ValueError('invalid training-only CQI reference')
    for kind, seeds, slots in [('train_short', c['short_episode_seeds'], c['short_episode_slots']),
                                ('validation', c['validation_seeds'], 5500)]:
        for seed in seeds:
            path = root / 'data/physical' / f'{kind}_seed_{seed}_slots_{slots}'
            if not (path / 'manifest.json').exists():
                progress(ctx, 'prepare', 'running', current=f'generate {kind} {seed}')
                save_bundle(path, generate(p['entry'], seed, slots, 10, f'diagnosis_{kind}'))
            b = load_bundle(path)
            if (b.seed, b.slots, b.split) != (seed, slots, f'diagnosis_{kind}'):
                raise ValueError('generated cache identity mismatch')
            candidates.append(dict(trace_id=f'S{seed}' if kind == 'train_short' else f'V{seed}',
                                   kind=kind, seed=seed, path=str(path)))
    for owner in c['policy_seeds']:
        original = read_json(formal_root / 'rl_runs' / f'C00_s{owner}' / 'result.json')
        for ep in range(5):
            seed = 600000 + owner * 100 + ep
            path = formal_root / 'data/rl_physical/formal/held_out_eval' / f'seed_{seed}_slots_5500'
            meta = read_json(path / 'manifest.json')
            if meta['physical_hash'] != original['physical_hashes'][ep]:
                raise ValueError('original evaluation trace mismatch')
            candidates.append(dict(trace_id=f'E{seed}', kind='test_seen', seed=seed, path=str(path),
                                   owner_seed=owner, original_episode=ep, theta_hash=original['theta_hashes'][ep]))
    caches = {}
    rows = []
    started = time.perf_counter()
    for i, item in enumerate(candidates):
        progress(ctx, 'prepare', 'running', current=item['trace_id'], completed=i, total=len(candidates))
        b = load_bundle(item['path'])
        if b.spec_hash != read_json(candidates[0]['path'] + '/manifest.json')['spec_hash']:
            raise ValueError('physical specification differs across pools')
        for name in ('manifest.json', 'physical.npz'):
            caches[str(Path(item['path']) / name)] = file_hash(Path(item['path']) / name)
        if not Path(item['path']).is_relative_to(root):
            # Read-only original files are also checked at each stage boundary.
            artifacts[str(Path(item['path']) / 'manifest.json')] = caches[str(Path(item['path']) / 'manifest.json')]
        gp = root / 'data/guidance' / f'{item["trace_id"]}.npz'
        identity = dict(physical_hash=b.physical_hash(), model_sha256=models['T00']['model_sha256'],
                        occupancy_sha256=p['entry']['prediction']['expected_sha256'], period_slots=10,
                        condition=condition, formal_protocol_hash=p['protocol_hash'])
        meta_path = gp.with_suffix('.json')
        if gp.exists() and meta_path.exists():
            gm = read_json(meta_path)
            if gm['identity'] != identity or file_hash(gp) != gm['file_sha256']:
                raise ValueError('guidance cache identity changed')
        else:
            trace, _, theta = configure_trace(b, p['entry'], predictor, condition, 10, False)
            arrays = {k: getattr(trace, k) for k in GUIDANCE_FIELDS}
            gp.parent.mkdir(parents=True, exist_ok=True)
            tmp = gp.with_suffix('.partial.npz')
            np.savez_compressed(tmp, **arrays)
            tmp.replace(gp)
            gm = dict(identity=identity, file_sha256=file_hash(gp), guidance_hash=array_hash(arrays),
                      theta_hash=theta['theta_hash'])
            write_json(meta_path, gm)
        if 'theta_hash' in item and gm['theta_hash'] != item['theta_hash']:
            raise ValueError('occupancy guidance reproduction mismatch')
        caches[str(gp)] = file_hash(gp)
        caches[str(meta_path)] = file_hash(meta_path)
        rows.append({**item, 'slots': b.slots, 'physical_hash': b.physical_hash(), 'guidance_path': str(gp),
                     'guidance_file_hash': gm['file_sha256'], 'guidance_hash': gm['guidance_hash']})
    obs_def = dict(state_features=STATE, config=environment_config(p['entry'], False, references['original_t00']),
                   normalization='current_cqi only; each policy carries its scaler; DQI normalization unchanged',
                   cqi_references=references, input_cutoff='CQI=t-1; DQI causal frozen 200-slot window; theta causal50')
    prep = dict(version=c['version'], config=c, source_hashes=ctx['sources'],
                formal_protocol_hash=p['protocol_hash'], input_artifacts=artifacts, cache_artifacts=caches,
                traces=rows, tasks=ctx['tasks'], references=references, observation_definition=obs_def,
                observation_hash=digest(obs_def), reference_provenance=dict(
                    kind='linear q95 of all raw reference-link rates, five original N10 training traces',
                    training_trace_ids=[f'X{s}' for s in c['train_trace_seeds']], quantile=.95,
                    test_or_validation_used=False, dqi_label_reference_unchanged=True),
                created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), prepare_seconds=time.perf_counter()-started)
    verify_dependencies(ctx)
    prep['signature'] = digest(prep)
    write_json(marker, prep)
    pd.DataFrame(ctx['tasks']).to_csv(root / 'tasks.csv', index=False)
    pd.DataFrame(rows).to_csv(root / 'trace_manifest.csv', index=False)
    for name, h in ctx['sources'].items():
        # Provenance copy only; live dependencies are guarded by hash checks.
        dest = root / 'source_snapshot' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    ctx['prepared'] = prep
    progress(ctx, 'prepare', 'completed', completed=len(rows), total=len(rows))
    return dict(signature=prep['signature'], traces=len(rows), training_tasks=len(ctx['tasks']), references=references)


def trace_item(ctx, trace_id):
    return next(row for row in ctx['prepared']['traces'] if row['trace_id'] == trace_id)


def load_trace(item, baseline=False):
    b = load_bundle(item['path'])
    if b.physical_hash() != item['physical_hash'] or file_hash(item['guidance_path']) != item['guidance_file_hash']:
        raise ValueError('trace/guidance hash changed')
    trace = b.trace()
    with np.load(item['guidance_path'], allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    if array_hash(values) != item['guidance_hash']:
        raise ValueError('guidance content changed')
    for key, value in values.items():
        getattr(trace, key)[:] = value
    if baseline:
        trace.dqi_source_slot[:] = -1
    return b, trace


def training_items(ctx, task):
    if task['organization'] == 'continuous':
        return [trace_item(ctx, f'X{task["train_trace_seed"]}')]
    return [trace_item(ctx, f'S{s}') for s in ctx['config']['short_episode_seeds']]


def reference(ctx, task):
    return ctx['prepared']['references'][task['cqi_reference_kind']]


def observation_identity(ctx, task):
    return digest(dict(definition=ctx['prepared']['observation_hash'],
                       cqi_reference_kind=task['cqi_reference_kind'], cqi_reference_mbps=reference(ctx, task),
                       system=task['system']))
