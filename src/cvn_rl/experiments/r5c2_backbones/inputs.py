from __future__ import annotations
from dataclasses import replace
import time
import numpy as np
import torch

from cvn_rl.experiments.r5c2_v2.physics import load_bundle
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.experiments.r5c2_v2.guidance import fill_theta, fill_dqi, freshness
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, environment_config, STATE
from cvn_rl.experiments.r5c2_v2.protocol import array_hash
from .protocol import read_json, file_hash, signed_write, signed_read, core_path, verify_original

DQI = ['dqi_predicted', 'fresh_dqi', 'dqi_age', 'dqi_validity_slots', 'dqi_source_slot', 'dqi_input_cutoff_slot']
THETA = ['theta', 'theta_input_cutoff_slot', 'theta_target_slot']


def condition(ctx, cid):
    return next(c for c in ctx['first']['conditions'] if c['condition_id'] == ('C00' if cid == 'B00' else cid))


def reference(ctx):
    return read_json(__import__('pathlib').Path(ctx['models']['T00']['model_path']).with_suffix('.meta.json'))['r_ref_mbps']


def cache_folder(ctx, cid, core):
    return ctx['root'] / 'inputs' / cid / core['id']


def save_cache(ctx, cid, core, trace, theta_hash):
    folder = cache_folder(ctx, cid, core); folder.mkdir(parents=True, exist_ok=True)
    arrays = {k: getattr(trace, k) for k in DQI + THETA}
    tmp = folder / 'guidance.partial.npz'; np.savez_compressed(tmp, **arrays); tmp.replace(folder / 'guidance.npz')
    c = condition(ctx, cid)
    meta = {'input_signature': ctx['input_signature'], 'condition_id': cid, 'core': core,
            'model_hash': ctx['models'][c['target_id']]['model_sha256'], 'theta_hash': theta_hash,
            'physical_hash': read_json(core_path(ctx, core) / 'manifest.json')['physical_hash'],
            'array_hash': array_hash(arrays), 'npz_sha256': file_hash(folder / 'guidance.npz'),
            'period_slots': 10 if c['group'] == 'main' else 500, 'target_id': c['target_id']}
    signed_write(folder / 'metadata.json', meta)
    return {'condition_id': cid, 'core_id': core['id'], 'metadata_sha256': file_hash(folder / 'metadata.json'), **meta}


def load_case(ctx, cid, core, bundle=None):
    folder = cache_folder(ctx, cid, core); meta = signed_read(folder / 'metadata.json')
    if meta['input_signature'] != ctx['input_signature'] or meta['core'] != core or meta['condition_id'] != cid:
        raise ValueError('cached guidance identity differs')
    if file_hash(folder / 'guidance.npz') != meta['npz_sha256']:
        raise ValueError('guidance file changed')
    b = bundle if bundle is not None else load_bundle(core_path(ctx, core))
    if b.physical_hash() != meta['physical_hash']:
        raise ValueError('physical core differs')
    with np.load(folder / 'guidance.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if set(arrays) != set(DQI + THETA) or array_hash(arrays) != meta['array_hash']:
        raise ValueError('guidance array identity differs')
    trace = replace(b.trace(), **arrays)
    return b, trace, meta


def prepare(ctx, resume=False, progress=None, device='cuda'):
    root = ctx['root']; marker = root / 'prepared.json'
    if marker.exists():
        if not resume:
            raise FileExistsError('inputs exist; use Resume')
        return verify_prepared(ctx)
    torch.set_num_threads(ctx['config']['torch_threads'])
    started = time.perf_counter(); original = verify_original(ctx)
    pre = read_json(ctx['source'] / 'data/preprocessing.json')
    models = {tid: FrozenDQIV2(m['model_path'], m['identity'], pre, device) for tid, m in ctx['models'].items()}
    entries = []; original_index = read_json(ctx['source'] / 'run_index.json')
    for number, core in enumerate(ctx['cores']):
        b = load_bundle(core_path(ctx, core)); trace = b.trace(); theta = fill_theta(b, trace, ctx['first']['entry'])
        source_result = original_index[f"B00_s{core['policy_seed']}"]['result']
        expected_theta = source_result['train_theta_hash'] if core['split'] == 'rl_train' else source_result['theta_hashes'][core['episode']]
        expected_physical = source_result['train_physical_hash'] if core['split'] == 'rl_train' else source_result['physical_hashes'][core['episode']]
        if theta['theta_hash'] != expected_theta or b.physical_hash() != expected_physical:
            raise ValueError('prepared inputs do not match original ESN physical/theta results')
        # Reuse neutral first-round defaults for B00 before any DQI inference.
        entries.append(save_cache(ctx, 'B00', core, trace, theta['theta_hash']))
        held = {}
        for cid in ctx['config']['conditions'][1:]:
            c = condition(ctx, cid); period = 10 if c['group'] == 'main' else 500
            key = (c['target_id'], period)
            if key not in held:
                fill_dqi(b, trace, models[c['target_id']], period, c, ctx['first']['entry'])
                held[key] = {k: getattr(trace, k).copy() for k in DQI}
            else:
                for k, v in held[key].items():
                    getattr(trace, k)[:] = v
                f = ctx['first']['entry']['freshness']
                source = trace.dqi_source_slot
                # rho is held at the same received source as the original implementation.
                rho = np.take_along_axis(b.arrays['rho'], np.maximum(source - 1, 0), axis=0)
                rho = np.where(source >= 0, rho, 0.)
                result = freshness(trace.dqi_predicted, trace.dqi_age, rho, f['t_min_ms'], f['t_max_ms'], c['scale'], c['rule'])
                trace.fresh_dqi[:] = np.where(source >= 0, result['fresh'], .5)
                trace.dqi_validity_slots[:] = result['validity_ms']
            entries.append(save_cache(ctx, cid, core, trace, theta['theta_hash']))
            if progress:
                progress.update(phase='prepare guidance', current=f"{cid}:{core['id']}", completed_inputs=len(entries), total_inputs=600)
        print(f"prepared core {number+1}/30: {core['id']} ({len(entries)}/600 guidance caches)", flush=True)
    files = {p.relative_to(root).as_posix(): file_hash(p) for p in (root / 'inputs').rglob('*') if p.is_file()}
    result = signed_write(marker, {'input_signature': ctx['input_signature'], 'passed': True, 'entries': entries,
                                   'files': files, 'original_files': original['files'], 'unique_cores': 30,
                                   'guidance_caches': 600, 'wall_seconds': time.perf_counter()-started,
                                   'predictors_retrained': 0, 'original_ESN_retrained': 0,
                                   'source_physical_and_theta_match': True})
    verify_prepared(ctx)
    return result


def verify_prepared(ctx):
    prepared = signed_read(ctx['root'] / 'prepared.json')
    if prepared['input_signature'] != ctx['input_signature'] or not prepared['passed']:
        raise ValueError('prepared input source differs')
    expected = {(c, r['id']) for c in ctx['config']['conditions'] for r in ctx['cores']}
    if {(r['condition_id'], r['core_id']) for r in prepared['entries']} != expected or len(prepared['entries']) != 600:
        raise ValueError('complete 600-case inputs required')
    for base, files in [(ctx['root'], prepared['files']), (__import__('cvn_rl.experiments.r5c2_v2.protocol', fromlist=['ROOT']).ROOT, prepared['original_files'])]:
        for rel, h in files.items():
            if file_hash(base / rel) != h:
                raise ValueError(f'prepared/protected file changed: {rel}')
    return prepared


def make_env(ctx, cid, trace, bundle, score_start=0):
    cfg = environment_config(ctx['first']['entry'], cid == 'B00', reference(ctx))
    env = PhysicalAccessEnv(trace, cfg, bundle, score_start)
    if cfg['state_features'] != STATE or cfg['action_mask_thresholds']['overlay_theta_min'] is not None:
        raise ValueError('first-round observation/mask semantics differ')
    return env
