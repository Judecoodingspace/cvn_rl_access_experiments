"""Locked-method fidelity, shared scoring and exact full-replay recovery."""
import copy
import os
from pathlib import Path

os.environ['CVN_RL_DEVICE'] = 'cpu'
import numpy as np
import pytest
import torch
torch.set_num_threads(1)

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.experiments.dyna_esn_v1.agent import target_max
from cvn_rl.experiments.dyna_esn_v2.agent import ControlledDynaESN
from cvn_rl.experiments.dyna_esn_v4 import engine, checkpoint
from cvn_rl.experiments.dyna_esn_v4.agents import Controller
from cvn_rl.experiments.dyna_esn_v4.evaluation import score, inference_cost, stability, frozen
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv

ROOT = Path(__file__).resolve().parents[1]
V1 = base.read_json(base.CONFIG)
FROZEN = base.read_json(ROOT / V1['historical_run'] / 'config.frozen.json')
CFG = base.read_json(engine.CONFIG)


def case(m=10):
    row = next(r for r in FROZEN['scenarios'] if r['num_channels'] == m)
    return {**copy.deepcopy(FROZEN), **{k:copy.deepcopy(v) for k,v in row.items() if k != 'name'}}


def settings():
    return {**V1['settings'], 'project_readouts':False, 'observation_scaling':'sqrt_d',
        'semantic_guard':False, 'hidden_size':8, 'epochs':2, 'batch_size':32, 'block_slots':8}


def make(method='dyna_esn_B', m=10, seed=71, slots=24):
    c = case(m)
    env = MultiVehicleAccessEnv(base.trace(c, seed, slots, 'v4_unit_train'), c)
    env.reset()
    return c, env, Controller(method, env, seed, settings())


@pytest.mark.parametrize('m', [10,15])
def test_locked_dyna_is_existing_B_bitwise(m):
    c, env, wrapped = make(m=m)
    other = MultiVehicleAccessEnv(env.trace, c)
    obs, infos = other.reset()
    reference = ControlledDynaESN(m, 10, 71, other.state_features, settings(), other.action_mask_thresholds)
    for _ in range(8):
        actions = reference.select_actions(obs, infos)
        obs, reward, done, _ = other.step(actions)
        infos = other.agent_infos()
        reference.observe(actions, reward, obs, done, infos)
    diag = reference.train_block()
    actual = engine.collect_block(env, wrapped, 8)
    assert wrapped.policy.parameter_hash() == reference.parameter_hash()
    assert wrapped.policy.rng.bit_generator.state == reference.rng.bit_generator.state
    assert actual['model_accepted_total'] == diag['model_accepted_total']
    assert actual['output_projections'] == 0
    assert wrapped.policy.settings['semantic_guard'] is False


@pytest.mark.parametrize('method', engine.METHODS)
def test_true_feedback_terminal_and_real_parameter_update(method):
    _, env, agent = make(method, slots=16)
    initial = agent.parameter_hash()
    diag = engine.collect_block(env, agent, 16)
    assert agent.env_steps == 16 and initial != agent.parameter_hash()
    assert diag['q_gradient_updates'] > 0
    if not agent.is_dyna:
        last = list(agent.policy.replay.data)[-10:]
        assert all(row.done for row in last)
        assert all(row.next_action_mask[0] for row in last)
        assert len(agent.policy.replay) == 160
        assert agent.policy.double_q
    else:
        assert not agent.policy.buffer


def test_terminal_target_and_true_hidden_prefix():
    _, env, agent = make(slots=9)
    engine.collect_block(env, agent, 8)
    obs, infos = env._observations(), env.agent_infos()
    actions = agent.select_actions(obs, infos)
    hidden = agent.policy.hq.copy()
    nxt, reward, done, _ = env.step(actions)
    agent.observe(actions, reward, nxt, done, env.agent_infos())
    row = agent.policy.buffer[-1]
    np.testing.assert_array_equal(row['hidden'], hidden)
    target = target_max(agent.policy.target, row['next_hidden'], row['next_mask'],
                        row['rewards'], row['done'], .9)
    np.testing.assert_array_equal(target, reward / 3)


@pytest.mark.parametrize('method', engine.METHODS)
def test_frozen_score_cost_packet_balance_and_full_training_state(method):
    c, env, agent = make(method)
    engine.collect_block(env, agent, 16)
    before = agent.runtime_hash()
    result = score(agent, c, [821,823], 4, 12, 'v4_unit_eval')
    cost = inference_cost(agent, env, 4)
    assert agent.runtime_hash() == before
    assert result['metrics']['slots'] == 24
    for row in result['episodes']:
        assert row['initial_inventory'] + row['generated_packets'] == row['final_inventory'] + row['dropped_packets'] + row['completed_packets']
        assert row['attempted'] == row['transmitted'] + row['contention_lost']
    assert cost['batch_size'] == 10 and cost['local_decision']['repetitions'] == 4
    assert cost['local_decision']['p95_ms'] >= cost['policy_only']['p95_ms']
    assert 'cpu' in cost['backend'] and cost['vram_peak_mib'] is None


@pytest.mark.parametrize('method', engine.METHODS)
def test_streaming_full_checkpoint_continues_bitwise(method, tmp_path):
    c, env, agent = make(method)
    engine.collect_block(env, agent, 16)
    ctx = dict(signature='unit')
    state = engine.state_for(agent, env, ctx, 'task', 1., [])
    path = tmp_path / 'active.pkl.gz'
    checkpoint.save(path, state)
    restored = checkpoint.load(path, 'unit', 'task', env.trace.trace_hash(), True)
    assert restored['agent'].runtime_hash() == agent.runtime_hash()
    other = MultiVehicleAccessEnv(env.trace, c)
    other.reset()
    other.__dict__.update(restored['environment'])
    engine.collect_block(env, agent, 8)
    engine.collect_block(other, restored['agent'], 8)
    if agent.is_dyna:
        # Real elapsed timers are intentionally not deterministic across runs.
        for obj in (agent, restored['agent']):
            obj.policy.model_seconds = obj.policy.q_seconds = 0.
            for key in obj.policy.last_block_diagnostics:
                if key.endswith('_seconds'):
                    obj.policy.last_block_diagnostics[key] = 0.
    assert agent.runtime_hash() == restored['agent'].runtime_hash()
    np.testing.assert_array_equal(env._observations(), other._observations())


def test_compact_policy_cannot_resume_and_corruption_rejected(tmp_path):
    _, env, agent = make('proposed_esn_ddqn')
    engine.collect_block(env, agent, 16)
    before = agent.runtime_hash()
    path = tmp_path / 'policy.pkl.gz'
    checkpoint.save(path, engine.state_for(agent, env, dict(signature='unit'), 'task', 1., []), compact=True)
    assert agent.runtime_hash() == before and len(agent.policy.replay) == 160
    state = checkpoint.load(path, 'unit', 'task')
    assert len(state['agent'].policy.replay) == 0
    assert state['agent'].parameter_hash() == agent.parameter_hash()
    with pytest.raises(ValueError, match='cannot resume'):
        checkpoint.load(path, 'unit', 'task', require_resume=True)
    with path.open('ab') as stream:
        stream.write(b'damage')
    with pytest.raises(ValueError, match='digest'):
        checkpoint.load(path, 'unit', 'task')


def small_context():
    cfg = copy.deepcopy(CFG)
    cfg.update(training_slots=16, checkpoint_slots=8, block_slots=8, validation_at=[0,8,16],
        validation_seeds=[821], validation_warmup=2, validation_scored=6,
        final_seeds=[931], final_warmup=2, final_scored=6, inference_repetitions=2,
        stability=dict(points=[0,8,16], goodput_relative_range_max=.05, plr_absolute_range_max=.05))
    return dict(config=cfg, signature='unit', settings=settings(), cases=[('unit',case())])


@pytest.mark.parametrize('method', engine.METHODS)
def test_task_resume_missing_evaluation_and_complete_replay_cleanup(tmp_path, monkeypatch, method):
    ctx = small_context()
    real = engine.ensure_evaluation
    triggered = False

    def interrupt(ctx, directory, agent, c, phase):
        nonlocal triggered
        if agent.env_steps == 8 and not triggered:
            triggered = True
            raise RuntimeError('interrupt after checkpoint before evaluation')
        return real(ctx, directory, agent, c, phase)
    monkeypatch.setattr(engine, 'ensure_evaluation', interrupt)
    with pytest.raises(RuntimeError, match='interrupt'):
        engine.train_task(ctx, tmp_path, 'unit', case(), 71, method)
    monkeypatch.setattr(engine, 'ensure_evaluation', real)
    result = engine.train_task(ctx, tmp_path, 'unit', case(), 71, method)
    assert result['training_joint_slots'] == 16
    directory = tmp_path / 'tasks' / result['task']
    assert not (directory / 'active.pkl.gz').exists()
    assert (directory / 'validation_00008.json').exists()
    assert len(list((directory / 'blocks').glob('*.json'))) == 2
    monkeypatch.setattr(engine, 'collect_block', lambda *a,**k:pytest.fail('completed task retrained'))
    assert engine.train_task(ctx, tmp_path, 'unit', case(), 71, method) == result
    with (directory / 'final_evaluation.json').open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError, match='artifact'):
        engine.train_task(ctx, tmp_path, 'unit', case(), 71, method)


def test_stability_is_validation_only_and_not_a_convergence_claim():
    rows = [dict(joint_slots=p,metrics=dict(per_vt_goodput_mbps=g,plr=.1))
            for p,g in [(20000,10),(25000,10.1),(30000,10.2)]]
    result = stability(rows, CFG['stability'])
    assert result['stable'] and not result['mathematical_convergence_certified']
    rows[-1]['metrics']['per_vt_goodput_mbps'] = 13
    assert stability(rows, CFG['stability'])['status'] == 'budget_limited_unstable'
    assert stability(rows[:1], CFG['stability'])['stable'] is None
    assert not set(CFG['validation_seeds']) & set(CFG['final_seeds'])


def test_replay_storage_bound_uses_capacity_not_measured_compression():
    _, env, agent = make('proposed_esn_ddqn')
    engine.collect_block(env, agent, 16)
    bound = checkpoint.storage_upper_bound(agent)
    assert bound['replay_capacity'] == 100000
    assert bound['active_replay_uncompressed_upper_mib'] > 100
    assert bound['full_run_disk_upper_mib'] < CFG['resources']['maximum_run_disk_mib']


def test_output_roots_protect_prior_runs_and_each_other(tmp_path):
    ctx = dict(sources={})
    old = ROOT / base.read_json(engine.parent.CONFIG)['result_root']
    with pytest.raises(ValueError, match='protected'):
        engine.validate_roots(ctx, old, tmp_path / 'pf')
    with pytest.raises(ValueError):
        engine.validate_roots(ctx, tmp_path / 'same', tmp_path / 'same' / 'pf')
