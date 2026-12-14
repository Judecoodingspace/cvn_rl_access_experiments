import numpy as np
import torch
from dataclasses import replace

from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi, fill_theta
from cvn_rl.simulation.revision_physics_spec import array_hash, file_hash, read_json
from .protocol import signed_read, signed_write, verify_files
from .scenarios import ensure_truth, load_truth, save_arrays

FIELDS = ['dqi_predicted', 'fresh_dqi', 'dqi_age', 'dqi_validity_slots', 'dqi_source_slot',
          'dqi_input_cutoff_slot', 'theta', 'theta_input_cutoff_slot', 'theta_target_slot']


def input_hash(bundle):
    return array_hash({k: bundle.arrays[k] for k in
                      ['snr_db', 'rss_dbm', 'bandwidth_mhz', 'rho', 'report_mask', 'occupancy']})


def load_predictor(ctx):
    torch.set_num_threads(ctx['config']['torch_threads'])
    if ctx['config']['device'] == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    r = ctx['model']
    preprocessing = read_json(ctx['formal_root'] / 'data/preprocessing.json')
    return FrozenDQIV2(r['model_path'], r['identity'], preprocessing, ctx['config']['device'])


def ensure_guidance(ctx, speed, seed, predictor, stage='formal'):
    condition = dict(condition_id='reference', speed_kmh=speed, changes={})
    base, _ = ensure_truth(ctx, condition, seed, stage)
    folder = ctx['root'] / stage / 'guidance' / f'speed{speed}' / f'eval{seed}'
    marker = folder / 'case.json'
    if marker.exists():
        meta = signed_read(marker, ctx); verify_files(meta['files'])
        if meta['input_hash'] != input_hash(base):
            raise ValueError('guidance input changed')
        return meta
    trace = base.trace()
    fill_theta(base, trace, ctx['formal']['entry'])
    fill_dqi(base, trace, predictor, 10, dict(scale=1., rule='exp'), ctx['formal']['entry'])
    arrays = {k: np.asarray(getattr(trace, k)) for k in FIELDS}
    path = folder / 'guidance.npz'; save_arrays(path, arrays)
    return signed_write(marker, ctx, dict(speed_kmh=speed, seed=seed, input_hash=input_hash(base),
                        guidance_hash=array_hash(arrays), files={str(path): file_hash(path)},
                        dqi_model_sha256=ctx['model']['model_sha256'],
                        theta_model_sha256=ctx['formal']['entry']['prediction']['expected_sha256'],
                        history_slots=dict(dqi=200, theta=50), update_slots=10, causal_cutoff='t-1'))


def configure_trace(ctx, bundle, speed, seed, stage='formal'):
    folder = ctx['root'] / stage / 'guidance' / f'speed{speed}' / f'eval{seed}'
    meta = signed_read(folder / 'case.json', ctx); verify_files(meta['files'])
    if (meta['input_hash'] != input_hash(bundle) or meta['speed_kmh'] != speed or meta['seed'] != seed
            or meta['dqi_model_sha256'] != ctx['model']['model_sha256']):
        raise ValueError('shared guidance is incompatible with this view')
    with np.load(folder / 'guidance.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in FIELDS}
    if array_hash(arrays) != meta['guidance_hash']:
        raise ValueError('guidance content hash differs')
    trace = bundle.trace()
    for k, v in arrays.items():
        getattr(trace, k)[:] = v
    return replace(trace, dqi_model_id='T00_frozen', dqi_model_hash=ctx['model']['model_sha256'],
                   prediction_model_hash=meta['theta_model_sha256'])
