"""Causal-control parity, semantic filtering, finite updates and crash recovery."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.experiments.dyna_esn_v1.agent import DynaESN, ObservationCodec
from cvn_rl.experiments.dyna_esn_v2 import engine
from cvn_rl.experiments.dyna_esn_v2 import agent as control
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = base.read_json(base.CONFIG)
CONFIG = base.read_json(engine.CONFIG)
FROZEN = base.read_json(ROOT / ORIGINAL['historical_run'] / 'config.frozen.json')


def case(m=10):
    scenario = next(s for s in FROZEN['scenarios'] if s['num_channels'] == m)
    return {**copy.deepcopy(FROZEN), **copy.deepcopy({k: v for k, v in scenario.items() if k != 'name'})}


def make(variant='v1_anchor', m=10, slots=24, seed=19, **overrides):
    c = case(m)
    env = MultiVehicleAccessEnv(base.trace(c, seed, slots, 'unit_v2'), c)
    env.reset()
    settings = {**ORIGINAL['settings'], **CONFIG['variants'][variant],
                'hidden_size': 8, 'epochs': 2, 'block_slots': 8, **overrides}
    a = control.ControlledDynaESN(m, 10, seed, env.state_features, settings, env.action_mask_thresholds)
    return c, env, a


def compare_numeric_state(a, b):
    for key in ('win', 'wrec', 'ein', 'erec', 'wq', 'we', 'target', 'hq', 'he'):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    for key in ('q_optimizer', 'e_optimizer'):
        left, right = getattr(a, key), getattr(b, key)
        assert left.t == right.t
        np.testing.assert_array_equal(left.m, right.m)
        np.testing.assert_array_equal(left.v, right.v)
    assert a.rng.bit_generator.state == b.rng.bit_generator.state
    for key in ('env_steps', 'blocks', 'unique_real_seen', 'generated', 'accepted', 'real_presentations', 'synthetic_presentations'):
        assert getattr(a, key) == getattr(b, key)


@pytest.mark.parametrize('m', [10, 15])
def test_v1_anchor_is_bitwise_identical_through_two_real_blocks(m):
    c, env, a = make(m=m)
    original_env = MultiVehicleAccessEnv(env.trace, c)
    original_env.reset()
    b = DynaESN(m, 10, a.seed, env.state_features, a.settings, env.action_mask_thresholds)
    for _ in range(2):
        for _ in range(8):
            left = a.select_actions(env._observations(), env.agent_infos())
            right = b.select_actions(original_env._observations(), original_env.agent_infos())
            np.testing.assert_array_equal(left, right)
            for actor, simulation, actions in ((a, env, left), (b, original_env, right)):
                obs, rewards, done, _ = simulation.step(actions)
                actor.observe(actions, rewards, obs, done, simulation.agent_infos())
        da, db = a.train_block(), b.train_block()
        compare_numeric_state(a, b)
        assert da['accepted_in_block'] == db['accepted_in_block']
        assert da['output_projections'] == db['output_projections']


@pytest.mark.parametrize('m', [10, 15])
def test_initial_parameters_and_rng_are_paired_across_variants(m):
    agents = [make(v, m=m)[2] for v in CONFIG['variants']]
    assert len({a.parameter_hash() for a in agents}) == 1
    assert len({a.fixed_hash() for a in agents}) == 1
    for a in agents[1:]:
        assert a.rng.bit_generator.state == agents[0].rng.bit_generator.state


def test_registered_single_factor_differences():
    variants = copy.deepcopy(CONFIG['variants'])
    for spec in variants.values():
        spec.pop('phase')
    a, b, c, d = (variants[k] for k in CONFIG['variants'])
    assert {k for k in a if a[k] != b[k]} == {'project_readouts'}
    assert {k for k in b if b[k] != c[k]} == {'observation_scaling'}
    assert {k for k in b if b[k] != d[k]} == {'semantic_guard'}


def test_output_overrides_cannot_touch_frozen_artifacts(tmp_path):
    ctx = dict(sources={'src/cvn_rl/experiments/dyna_esn_v1/agent.py': 'frozen'})
    run, pf = ROOT / CONFIG['result_root'], ROOT / CONFIG['preflight_root']
    engine.validate_output_roots(ctx, run, pf)
    with pytest.raises(ValueError, match='protected'):
        engine.validate_output_roots(ctx, ROOT / ORIGINAL['result_root'] / 'new_subdirectory', pf)
    with pytest.raises(ValueError, match='frozen'):
        engine.validate_output_roots(ctx, ROOT / 'src', pf)
    with pytest.raises(ValueError, match='nonoverlapping'):
        engine.validate_output_roots(ctx, run, run / 'preflight')


@pytest.mark.parametrize('thresholds', [None, {'overlay_theta_min': None, 'underlay_theta_min': None}])
def test_vectorized_mask_equals_original_including_boundaries(thresholds):
    _, env, a = make()
    a.codec.thresholds = thresholds
    legacy = ObservationCodec(10, env.state_features, thresholds=thresholds)
    units = np.random.default_rng(7).uniform(size=(100, a.d))
    for key, boundary in [('theta', .35), ('delta', .5), ('power_cap', .2)]:
        units[0, a.codec.slices[key]] = boundary
    units[1, a.codec.slices['queue_occupancy']] = 0
    encoded = units / a.codec.root_dim
    np.testing.assert_array_equal(a.codec.masks(encoded), legacy.masks(encoded))


def test_units_round_trip_and_filter_metric_remain_canonical():
    _, env, a = make('readout_free')
    _, _, b = make('units_only')
    obs = env._observations()
    z, u = a.codec.encode(obs), b.codec.encode(obs)
    np.testing.assert_allclose(u / np.sqrt(a.d), z, atol=1e-16)
    perturbed = u + np.random.default_rng(11).normal(0, .1, u.shape)
    pa = a.codec.project_prediction(perturbed / np.sqrt(a.d), obs)
    pb = b.codec.project_prediction(perturbed, obs)
    np.testing.assert_allclose(pb / np.sqrt(a.d), pa, atol=1e-16)
    pred_a, pred_b = np.column_stack([pa, np.full(10, .2)]), np.column_stack([pb, np.full(10, .2)])
    label_a, label_b = np.column_stack([z, np.full(10, -.1)]), np.column_stack([u, np.full(10, -.1)])
    masks = np.stack([i['action_mask'] for i in env.agent_infos()])
    da, db = a.classify(pred_a, label_a, masks), b.classify(pred_b, label_b, masks)
    np.testing.assert_allclose(da[0], db[0], atol=1e-15)
    np.testing.assert_array_equal(da[1], db[1])
    np.testing.assert_array_equal(a.codec.masks(pa), b.codec.masks(pb))


def test_semantic_gate_rejects_numerically_perfect_but_incompatible_mask():
    _, env, a = make('mask_guard')
    obs = env._observations()
    prediction = np.column_stack([a.codec.encode(obs), np.zeros(10)])
    true_masks = a.codec.masks(prediction[:, :a.d])
    true_masks[:, 1] = ~true_masks[:, 1]
    error, numerical, semantic, accepted, predicted_masks = a.classify(prediction, prediction.copy(), true_masks)
    assert numerical.all() and np.all(error == 0)
    assert not semantic.any() and not accepted.any()
    assert np.any(predicted_masks != true_masks)


def test_preupdate_filter_and_synthetic_bootstrap_use_predicted_mask(monkeypatch):
    _, env, a = make('readout_free', epochs=1, tau=100)
    engine.collect(env, a, 8)
    data = {k: np.concatenate([r[k] for r in a.buffer]) for k in a.buffer[0]}
    raw = data['model_hidden'] @ a.we.T
    prediction = raw.copy()
    prediction[:, :a.d] = a.codec.project_prediction(raw[:, :a.d], data['current_obs'])
    prediction[:, -1] = np.clip(raw[:, -1], -1, 1)
    masks = a.codec.masks(prediction[:, :a.d])
    calls = []
    original = control.target_max

    def record(w, hidden, masks, *args):
        calls.append(masks.copy())
        return original(w, hidden, masks, *args)

    monkeypatch.setattr(control, 'target_max', record)
    diag = a.train_block()
    assert diag['accepted_in_block'] == 80
    np.testing.assert_array_equal(calls[0], data['next_mask'])
    np.testing.assert_array_equal(calls[1], masks)
    assert np.any(calls[1] != calls[0])


def test_only_readout_projection_is_removed():
    _, env_a, a = make('v1_anchor')
    _, env_b, b = make('readout_free')
    fixed = a.fixed_hash()
    for actor, env in ((a, env_a), (b, env_b)):
        actor.wq *= 1000
        actor.we *= 1000
        engine.collect(env, actor, 8)
    da, db = a.train_block(), b.train_block()
    assert da['output_projections'] > 0 and db['output_projections'] == 0
    assert da['q_output_norm'] <= 10 + 1e-12 and da['model_output_norm'] <= 1 + 1e-12
    assert db['q_output_norm'] > 10 and db['model_output_norm'] > 1
    assert a.fixed_hash() == b.fixed_hash() == fixed


@pytest.mark.parametrize('variant', list(CONFIG['variants']))
def test_resume_and_evaluation_restore_full_state_and_packet_balance(tmp_path, variant):
    c, env, a = make(variant, slots=24)
    engine.collect(env, a, 8)
    a.train_block()
    cp = tmp_path / 'latest.pkl'
    base.save_checkpoint(cp, a, env, 'v2-unit', 1.5)
    other = MultiVehicleAccessEnv(env.trace, c)
    other.reset()
    b, seconds = base.load_checkpoint(cp, other, 'v2-unit')
    engine.reconcile_block(tmp_path, b)  # crash after checkpoint, before ledger
    assert (tmp_path / 'blocks/001.json').exists() and seconds == 1.5
    engine.collect(env, a, 8)
    engine.collect(other, b, 8)
    a.train_block()
    b.train_block()
    compare_numeric_state(a, b)
    before = b.runtime_hash()
    summary, rows = engine.evaluate(b, c, [base.trace(c, 73, 20, 'unit_eval')], warmup=5, stride=2)
    assert b.runtime_hash() == before
    assert summary['slots'] == 15 and summary['probe_samples_count'] == 80
    assert rows[0]['initial_inventory'] + rows[0]['generated_packets'] - rows[0]['dropped_packets'] - rows[0]['completed_packets'] == rows[0]['final_inventory']
    if variant == 'mask_guard':
        assert summary['accepted_wrong_count'] == 0


def test_phase_runner_and_resume_missing_final_evaluation(tmp_path, monkeypatch):
    cfg = copy.deepcopy(CONFIG)
    cfg.update(training_seeds=[31], training_slots=16, evaluation_at=[0, 8, 16],
               evaluation_trace_seeds=[1001], evaluation_warmup_slots=2, evaluation_scored_slots=6)
    cfg['resources'] = {k: 0 if k.startswith('minimum_') else v for k, v in cfg['resources'].items()}
    settings = {**ORIGINAL['settings'], 'hidden_size': 8, 'epochs': 1, 'block_slots': 8}
    ctx = dict(config=cfg, base_settings=settings, cases=[('unit', case())], signature='v2-unit-runner',
               sources={}, original_result_hashes={})
    monkeypatch.setattr(engine, 'context', lambda: ctx)
    monkeypatch.setattr(engine, 'verify', lambda *args: {'passed': True})
    with pytest.raises(ValueError, match='finish matching'):
        engine.run(ctx, tmp_path, tmp_path, 'normalization')
    result = engine.run(ctx, tmp_path, tmp_path, 'all')
    assert result['completed_tasks'] == 4
    directory = tmp_path / 'tasks' / engine.task_name('readout_free', 'unit', 31)
    # Recreate interruption after committing last train block, before evaluation.
    (directory / 'final_metrics.json').unlink()
    (directory / 'evaluation_00016.json').unlink()
    (directory / 'blocks/002.json').unlink()
    engine.run(ctx, tmp_path, tmp_path, 'readout')
    assert (directory / 'evaluation_00016.json').exists()
    assert (directory / 'blocks/002.json').exists()
    ledger = [base.read_json(p) for p in sorted((directory / 'blocks').glob('*.json'))]
    assert [r['block'] for r in ledger] == [1, 2]
    assert (tmp_path / 'tables/paired_deltas.csv').exists()
