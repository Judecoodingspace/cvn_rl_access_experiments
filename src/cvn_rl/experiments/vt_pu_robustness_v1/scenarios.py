from copy import deepcopy
import numpy as np

from cvn_rl.simulation.revision_physics import generate, PhysicalBundle, save_bundle, load_bundle
from cvn_rl.simulation.revision_physics_spec import array_hash, digest, file_hash
from cvn_rl.simulation.revision_scenarios import (
    scenario_entry, observation_variant, component_hashes, OBSERVATION_ARRAYS, spec_hash,
)
from .protocol import signed_read, signed_write, verify_files


def world(condition):
    link = condition['changes'].get('vt_pu_link_override', {})
    tag = ('joint' if len(link) == 2 else 'shadow6' if 'shadow_sigma_db' in link
           else 'rayleigh' if link else 'reference')
    return f'speed{condition["speed_kmh"]}_{tag}'


def world_entry(entry, condition):
    fields = dict(speed_kmh=condition['speed_kmh'], position_error_distribution='uniform')
    if condition['changes'].get('vt_pu_link_override'):
        fields['link_overrides'] = {'vt_pu': deepcopy(condition['changes']['vt_pu_link_override'])}
    return scenario_entry(entry, {'physics': fields})


def information_changes(condition):
    return {k: v for k, v in condition['changes'].items() if k != 'vt_pu_link_override'}


def observation_diagnostics(b):
    a = b.arrays
    t = np.arange(b.slots)
    effective_source = a['cam_source_slot'][a['cap_source_slot']]
    return dict(cap_age_slots=t - a['cap_source_slot'], effective_cam_source_slot=effective_source,
                effective_cam_age_ms=(t - effective_source).astype(float))


def save_arrays(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.partial.npz')
    np.savez_compressed(tmp, **arrays); tmp.replace(path)
    return file_hash(path)


def ensure_truth(ctx, condition, seed, stage='formal'):
    entry = world_entry(ctx['formal']['entry'], condition)
    folder = ctx['root'] / stage / 'truth' / world(condition) / f'eval{seed}'
    marker = folder / 'case.json'
    if marker.exists():
        meta = signed_read(marker, ctx); verify_files(meta['files'])
        return load_truth(ctx, condition, seed, stage), meta
    slots = ctx['config']['warmup_slots'] + ctx['config']['scored_slots']
    tag = world(condition)
    if tag.endswith('_reference'):
        b = generate(entry, seed, slots, 10, f'vt_pu_{stage}')
        save_bundle(folder, b)
        files = {str(folder / n): file_hash(folder / n) for n in ['physical.npz', 'manifest.json']}
        parent = None
    else:
        reference = dict(condition_id=f'reference_{condition["speed_kmh"]}',
                         speed_kmh=condition['speed_kmh'], changes={})
        base, _ = ensure_truth(ctx, reference, seed, stage)
        b = generate(entry, seed, slots, 10, f'vt_pu_{stage}')
        for k in base.arrays:
            if k != 'gain_pu_true':
                np.testing.assert_array_equal(base.arrays[k], b.arrays[k], err_msg=f'link isolation: {k}')
        path = folder / 'gain_pu_true.npz'
        files = {str(path): save_arrays(path, {'gain_pu_true': b.arrays['gain_pu_true']})}
        parent = world(reference)
    meta = signed_write(marker, ctx, dict(world=tag, seed=seed, slots=slots, entry=entry,
                        spec_hash=b.spec_hash, components=component_hashes(b), files=files, parent=parent))
    return b, meta


def load_truth(ctx, condition, seed, stage='formal'):
    folder = ctx['root'] / stage / 'truth' / world(condition) / f'eval{seed}'
    meta = signed_read(folder / 'case.json', ctx); verify_files(meta['files'])
    if meta['seed'] != seed or meta['world'] != world(condition):
        raise ValueError('truth identity mismatch')
    if meta['parent'] is None:
        b = load_bundle(folder)
    else:
        reference = dict(condition_id='reference', speed_kmh=condition['speed_kmh'], changes={})
        base = load_truth(ctx, reference, seed, stage)
        with np.load(folder / 'gain_pu_true.npz', allow_pickle=False) as z:
            arrays = {**base.arrays, 'gain_pu_true': z['gain_pu_true']}
        b = PhysicalBundle(arrays, base.slots, 0, seed, base.split, meta['spec_hash'])
    if component_hashes(b) != meta['components']:
        raise ValueError('truth content hash differs')
    return b


def ensure_view(ctx, condition, seed, stage='formal'):
    folder = ctx['root'] / stage / 'views' / condition['condition_id'] / f'eval{seed}'
    marker = folder / 'case.json'
    if marker.exists():
        return load_view(ctx, condition, seed, stage), signed_read(marker, ctx)
    base, truth_meta = ensure_truth(ctx, condition, seed, stage)
    b, entry = observation_variant(base, truth_meta['entry'], information_changes(condition))
    path = folder / 'observation.npz'
    save_arrays(path, {k: b.arrays[k] for k in OBSERVATION_ARRAYS})
    diagnostics = observation_diagnostics(b)
    gain_db = 10 * np.log10(b.arrays['gain_pu_estimated'] / b.arrays['gain_pu_true'])
    warmup = ctx['config']['warmup_slots']
    def summary(x):
        x = np.asarray(x)[warmup:]
        return dict(min=float(x.min()), max=float(x.max()), mean=float(x.mean()),
                    q01=float(np.quantile(x, .01)), q05=float(np.quantile(x, .05)),
                    q50=float(np.quantile(x, .5)), q95=float(np.quantile(x, .95)),
                    q99=float(np.quantile(x, .99)))
    hist, edges = np.histogram(gain_db[warmup:], bins=np.r_[-np.inf, np.arange(-40, 42, 2), np.inf])
    meta = signed_write(marker, ctx, dict(condition=condition, seed=seed, entry=entry,
                        parent_world=world(condition), parent_components=truth_meta['components'],
                        spec_hash=b.spec_hash, components=component_hashes(b),
                        files={str(path): file_hash(path)},
                        diagnostics=dict(cap_fraction=summary(b.arrays['power_cap']),
                          estimated_over_true_db=summary(gain_db),
                          gain_error_histogram=dict(edges_db=[None if not np.isfinite(x) else float(x) for x in edges],
                                                   counts=hist.tolist(), first_last_bins='unbounded tails'),
                          effective_cam_age_ms=summary(diagnostics['effective_cam_age_ms']),
                          cap_age_slots=summary(diagnostics['cap_age_slots']),
                          position_error_std_m=entry['physics']['position_error_std_m'],
                          injected_gain_bias_db=entry['physics']['estimated_gain_bias_db'],
                          protection_margin=entry['physics']['protection_margin'])))
    return b, meta


def load_view(ctx, condition, seed, stage='formal'):
    folder = ctx['root'] / stage / 'views' / condition['condition_id'] / f'eval{seed}'
    meta = signed_read(folder / 'case.json', ctx); verify_files(meta['files'])
    if meta['condition'] != condition or meta['seed'] != seed:
        raise ValueError('view identity mismatch')
    base = load_truth(ctx, condition, seed, stage)
    if component_hashes(base) != meta['parent_components']:
        raise ValueError('view parent changed')
    with np.load(folder / 'observation.npz', allow_pickle=False) as z:
        arrays = {**base.arrays, **{k: z[k] for k in z.files}}
    b = PhysicalBundle(arrays, base.slots, 0, seed, base.split, meta['spec_hash'])
    if component_hashes(b) != meta['components'] or b.spec_hash != spec_hash(meta['entry'], 10):
        raise ValueError('view content/spec differs')
    return b
