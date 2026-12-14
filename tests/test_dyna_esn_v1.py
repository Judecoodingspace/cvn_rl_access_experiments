"""Behavioral checks for Dyna mechanisms, causal state isolation and accounting."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from cvn_rl.experiments.dyna_esn_v1.agent import (
    Adam, DynaESN, ObservationCodec, q_loss_gradient, reservoir_matrix, target_max,
)
from cvn_rl.experiments.dyna_esn_v1 import engine
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / 'configs/r2c3_dyna_esn_table_v_vi_v1.json').read_text())
FROZEN = json.loads((ROOT / CONFIG['historical_run'] / 'config.frozen.json').read_text())


def case(m=10):
    s = next(s for s in FROZEN['scenarios'] if s['num_channels'] == m)
    return {**copy.deepcopy(FROZEN), **copy.deepcopy({k: v for k, v in s.items() if k != 'name'})}


def setting(**kwargs):
    return {**CONFIG['settings'], 'epochs': 2, 'hidden_size': 8, 'block_slots': 8, **kwargs}


def collect(env, agent, slots):
    obs, infos = env._observations(), env.agent_infos()
    chosen = []
    for _ in range(slots):
        actions = agent.select_actions(obs, infos)
        chosen.append(actions.copy())
        obs, reward, done, _ = env.step(actions)
        infos = env.agent_infos()
        agent.observe(actions, reward, obs, done, infos)
    return np.stack(chosen)


def make(m=10, slots=32, seed=19, **kwargs):
    c = case(m)
    tr = engine.trace(c, seed, slots, 'unit_dyna')
    env = MultiVehicleAccessEnv(tr, c)
    env.reset()
    return c, env, engine.agent_for(env, seed, setting(**kwargs))


def test_readout_gradient_finite_difference_and_adam_reduces_loss():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(3, 4))
    h = rng.normal(size=(7, 4))
    actions = np.array([0, 1, 1, 2, 0, 2, 1])
    target = rng.normal(size=7)
    loss, grad = q_loss_gradient(w, h, actions, target)
    for index in [(0, 0), (1, 2), (2, 3)]:
        plus, minus = w.copy(), w.copy()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        numeric = (q_loss_gradient(plus, h, actions, target)[0] - q_loss_gradient(minus, h, actions, target)[0]) / 2e-6
        assert grad[index] == pytest.approx(numeric, rel=1e-6)
    optimizer = Adam.zeros(w)
    optimizer.step(w, grad, .001)
    assert q_loss_gradient(w, h, actions, target)[0] < loss


def test_algorithm3_spectral_bounds_and_no_leaky_update():
    for dimensions in [(64, 66), (64, 64), (64, 96)]:
        w = reservoir_matrix(np.random.default_rng(3), *dimensions, .6, True)
        assert np.linalg.norm(w, ord=2) <= .6 + 1e-12
    _, env, agent = make()
    obs, infos = env._observations(), env.agent_infos()
    agent.eval_mode = True
    agent.select_actions(obs, infos)
    np.testing.assert_allclose(agent.hq, np.tanh(agent.codec.encode(obs) @ agent.win.T))


def test_target_is_target_max_and_terminal_does_not_bootstrap():
    target = np.array([[1., 0.], [4., 0.], [9., 0.]])
    hidden = np.array([[1., 0.], [1., 0.]])
    masks = np.array([[True, True, False], [True, True, True]])
    result = target_max(target, hidden, masks, np.array([2., 2.]), np.array([0., 1.]), .9)
    np.testing.assert_allclose(result, [5.6, 2.])


@pytest.mark.parametrize('m,dim,actions', [(10, 66, 21), (15, 96, 31)])
def test_case_dimensions_and_normalization(m, dim, actions):
    _, env, agent = make(m)
    obs, infos = env._observations(), env.agent_infos()
    assert obs.shape == (10, dim) and agent.actions == actions
    assert np.max(np.linalg.norm(agent.codec.encode(obs), axis=1)) <= 1 + 1e-12
    selected = agent.select_actions(obs, infos)
    assert all(info['action_mask'][a] for info, a in zip(infos, selected))


def test_local_recurrent_state_permutation_is_not_cross_vehicle_history():
    _, env, a = make()
    obs, infos = env._observations(), env.agent_infos()
    b = a.clone()
    a.eval_mode = b.eval_mode = True
    a.select_actions(obs, infos)
    permutation = np.arange(10)[::-1]
    b.select_actions(obs[permutation], [infos[i] for i in permutation])
    np.testing.assert_array_equal(a.hq[permutation], b.hq)
    assert np.all(a.he == 0)  # environment model is not advanced by evaluation decisions


@pytest.mark.parametrize('tau,all_accepted', [(0., False), (100., True)])
def test_filter_extremes_reservoir_freezing_and_no_synthetic_state_pollution(tau, all_accepted):
    _, env, agent = make(tau=tau)
    fixed = [x.copy() for x in [agent.win, agent.wrec, agent.ein, agent.erec]]
    collect(env, agent, 8)
    hq, he, q, e = agent.hq.copy(), agent.he.copy(), agent.wq.copy(), agent.we.copy()
    diag = agent.train_block()
    assert diag['unique_real_transitions'] == 80
    assert diag['model_generated_in_block'] == 160
    assert diag['accepted_in_block'] == (160 if all_accepted else 0)
    assert diag['duration_augmentation_samples'] == 0
    for before, after in zip(fixed, [agent.win, agent.wrec, agent.ein, agent.erec]):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(hq, agent.hq)
    np.testing.assert_array_equal(he, agent.he)
    assert not np.array_equal(q, agent.wq) and not np.array_equal(e, agent.we)
    assert not agent.buffer


def test_filter_uses_epoch_pre_update_predictions():
    _, env, agent = make(epochs=1, tau=.5)
    collect(env, agent, 8)
    data = {k: np.concatenate([r[k] for r in agent.buffer]) for k in agent.buffer[0]}
    prediction = data['model_hidden'] @ agent.we.T
    prediction[:, :agent.d] = agent.codec.project_prediction(prediction[:, :agent.d], data['current_obs'])
    prediction[:, agent.d] = np.clip(prediction[:, agent.d], -1, 1)
    labels = np.column_stack([data['next_encoded'], data['rewards']])
    accepted = np.count_nonzero(np.linalg.norm(prediction - labels, axis=1) <= .5)
    assert agent.train_block()['accepted_in_block'] == accepted


def test_real_only_disables_generated_samples_but_trains_q():
    _, env, agent = make(use_model_samples=False)
    q, e = agent.wq.copy(), agent.we.copy()
    collect(env, agent, 8)
    result = agent.train_block()
    assert result['model_generated_total'] == result['model_accepted_total'] == 0
    assert agent.e_optimizer.t == 0
    np.testing.assert_array_equal(e, agent.we)
    assert not np.array_equal(q, agent.wq)


def test_synthetic_mask_uses_its_own_predicted_queue_and_cap():
    _, env, agent = make()
    obs = env._observations()
    predicted = np.zeros_like(obs)
    slices = agent.codec.slices
    predicted[:, slices['delta']] = 1
    predicted[:, slices['theta']] = 1
    predicted[:, slices['power_cap']] = 1
    projected = agent.codec.project_prediction(predicted / np.sqrt(agent.d), obs)
    masks = agent.codec.masks(projected)
    assert masks[:, 0].all() and not masks[:, 1:].any()  # predicted empty queues
    predicted[:, slices['queue_occupancy']] = 1
    predicted[:, slices['power_cap']] = 0
    masks = agent.codec.masks(agent.codec.project_prediction(predicted / np.sqrt(agent.d), obs))
    assert masks[:, 1::2].all() and not masks[:, 2::2].any()


def test_streaming_counts_equal_historical_aggregator():
    from cvn_rl.multi_metrics import summarize_multi_vehicle_records
    c, env, agent = make(slots=40)
    records, counts = [], engine.Counts()
    obs, infos = env._observations(), env.agent_infos()
    for _ in range(40):
        actions = agent.select_actions(obs, infos)
        obs, _, _, record = env.step(actions)
        infos = env.agent_infos()
        records.append(record)
        counts.add(record)
    historical = summarize_multi_vehicle_records(records, {}, c)
    streamed = counts.result(10)
    for key in ['plr', 'pu_access_violation_rate', 'contention_loss_rate', 'pu_active_violation_rate',
                'generated_packets', 'dropped_packets', 'completed_packets', 'unfinished_packets', 'total_served_bits']:
        assert streamed[key] == pytest.approx(historical[key])
    assert streamed['per_vt_goodput_mbps'] == pytest.approx(historical['served_goodput_mbps'] / 10)


def test_checkpoint_resume_two_blocks_and_evaluation_restore(tmp_path):
    c, env, agent = make(slots=24)
    collect(env, agent, 8)
    agent.train_block()
    path = tmp_path / 'latest.pkl'
    engine.save_checkpoint(path, agent, env, 'unit-signature', 1.5)
    # A crash can occur after the atomic data commit but before sidecar commit.
    path.with_suffix('.sha256.json').write_text('{"stale": true}')
    expected_actions = collect(env, agent, 8)
    expected_diag = agent.train_block()
    other = MultiVehicleAccessEnv(env.trace, c)
    other.reset()
    restored, elapsed = engine.load_checkpoint(path, other, 'unit-signature')
    np.testing.assert_array_equal(collect(other, restored, 8), expected_actions)
    actual_diag = restored.train_block()
    assert elapsed == 1.5 and agent.parameter_hash() == restored.parameter_hash()
    assert actual_diag['model_accepted_total'] == expected_diag['model_accepted_total']
    before = restored.runtime_hash()
    result, _ = engine.evaluate(restored, c, [engine.trace(c, 998, 12, 'unit_eval')])
    assert restored.runtime_hash() == before
    assert result['evaluation_parameters_frozen'] and result['evaluation_runtime_restored']
    path.write_bytes(path.read_bytes() + b'corrupt')
    with pytest.raises(ValueError, match='integrity'):
        engine.load_checkpoint(path, other, 'unit-signature')


def test_unsupported_schema_and_nonfinite_observations_rejected():
    with pytest.raises(ValueError, match='schema'):
        ObservationCodec(10, ['delta', 'theta'])
    _, env, agent = make()
    obs = env._observations()
    obs[0, 0] = np.nan
    with pytest.raises(ValueError, match='nonfinite'):
        agent.codec.encode(obs)


def test_formal_orchestrator_small_matrix_and_completed_task_skip(tmp_path, monkeypatch):
    # Diagnostic fixture exercises the real orchestration with a small matrix.
    # context() rejects these sizes in the public formal CLI.
    cfg = copy.deepcopy(CONFIG)
    cfg.update(seeds=[1], training_slots=16, evaluation_slots=12, evaluation_episodes=2,
               settings=setting(epochs=1))
    ctx = dict(config=cfg, cases=[('competitive_unit', case(10)), ('abundant_unit', case(15))],
               signature='unit-runner', sources={'unit': 'fixture'})
    monkeypatch.setattr(engine, 'verify', lambda *args: {'passed': True})
    monkeypatch.setattr(engine, 'resource_check', lambda *args: None)
    monkeypatch.setattr(engine, 'context', lambda: ctx)
    result = engine.run(ctx, tmp_path, tmp_path / 'preflight')
    assert result['passed'] and result['completed_tasks'] == 2
    assert engine.read_json(tmp_path / 'progress.json')['completed_tasks'] == 2
    for task in (tmp_path / 'tasks').iterdir():
        record = engine.read_json(task / 'final_metrics.json')
        assert record['training_joint_slots'] == 16
        assert record['unique_real_transitions'] == 160
        assert engine.read_json(task / 'inference_cost.json')['complete_10_vt_decision']['repetitions'] == 500
    before = {p: p.read_bytes() for p in (tmp_path / 'tasks').rglob('blocks.jsonl')}
    assert engine.run(ctx, tmp_path, tmp_path / 'preflight')['completed_tasks'] == 2
    assert all(p.read_bytes() == b for p, b in before.items())
