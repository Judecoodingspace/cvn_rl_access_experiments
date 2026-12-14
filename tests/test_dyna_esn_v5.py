"""Checks specific to the legacy append scope; old B/recovery tests remain intact."""
import copy
import os
from pathlib import Path

os.environ['CVN_RL_DEVICE'] = 'cpu'
import numpy as np
import pytest
import torch
torch.set_num_threads(1)

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.experiments.dyna_esn_v4 import engine as v4
from cvn_rl.experiments.dyna_esn_v4.agents import Controller
from cvn_rl.experiments.dyna_esn_v5 import engine
from cvn_rl.experiments.dyna_esn_v5.evaluation import (ArchitectureProxy, architecture, assert_architecture,
    final_specs, paired_cost, score, state_pool)
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv

ROOT = base.ROOT
CFG = base.read_json(engine.CONFIG)
FROZEN = base.read_json(ROOT / CFG['historical_run'] / 'config.frozen.json')
V1 = base.read_json(base.CONFIG)


def case(m=10):
    row = next(r for r in FROZEN['scenarios'] if r['num_channels'] == m)
    return {**copy.deepcopy(FROZEN), **{k:copy.deepcopy(v) for k,v in row.items() if k != 'name'}}


def settings():
    return {**V1['settings'], 'project_readouts':False, 'observation_scaling':'sqrt_d',
        'semantic_guard':False, 'hidden_size':8, 'epochs':2, 'batch_size':32, 'block_slots':8}


def make(m=10, slots=16):
    c = case(m)
    env = MultiVehicleAccessEnv(base.trace(c, 71, slots, 'v5_unit_train'), c)
    env.reset()
    return c, env, Controller('dyna_esn_B', env, 71, settings())


def test_exact_legacy_seed_split_length_and_no_warmup():
    for seed in range(1,6):
        specs = final_specs(CFG, seed)
        assert len(specs) == 5
        assert [s['seed'] for s in specs] == [2000033 + seed * 20011 + i * 193 for i in range(5)]
        assert [s['split'] for s in specs] == [f'rl_final_eval_{i}' for i in range(5)]
        assert all(s['warmup'] == 0 and s['scored'] == 5000 for s in specs)


@pytest.mark.parametrize('m', [10,15])
def test_zero_warmup_pooling_matches_old_aggregator(m):
    from cvn_rl.multi_metrics import summarize_multi_vehicle_records
    c, _, agent = make(m)
    records = []
    specs = [dict(seed=base.final_seed(1,i), episode_index=i, split=f'rl_final_eval_{i}', warmup=0, scored=16)
             for i in range(2)]
    before = agent.runtime_hash()
    result = score(agent, c, specs, records)
    old = summarize_multi_vehicle_records(records, {}, c)
    for key in ['plr','pu_access_violation_rate','contention_loss_rate','pu_active_violation_rate',
                'generated_packets','dropped_packets','completed_packets','unfinished_packets','total_served_bits']:
        assert result['metrics'][key] == pytest.approx(old[key])
    assert result['metrics']['per_vt_goodput_mbps'] == pytest.approx(old['served_goodput_mbps'] / 10)
    assert result['metrics']['slots'] == 32
    assert agent.runtime_hash() == before
    assert all(r['initial_inventory'] == 0 and r['warmup_slots'] == 0 for r in result['episodes'])
    assert [r['split'] for r in result['episodes']] == [s['split'] for s in specs]


@pytest.mark.parametrize('m,expected_mac', [(10,28906),(15,35616)])
def test_esn_architecture_and_no_training_api(m, expected_mac, monkeypatch):
    _, env, _ = make(m)
    proxy = ArchitectureProxy(env, 1)
    scenario = next(k for k in CFG['historical_esn_architecture'] if k.startswith('M' + str(m) + '_'))
    d = env._observations().shape[1]
    desc = assert_architecture(proxy, CFG['historical_esn_architecture'][scenario], d)
    assert desc['dense_macs_per_vt'] == expected_mac
    monkeypatch.setattr(proxy.policy, 'observe_batch', lambda *a,**k:pytest.fail('ESN feedback'))
    monkeypatch.setattr(proxy.policy.optimizer, 'step', lambda *a,**k:pytest.fail('ESN gradient update'))
    proxy.select_actions(env._observations(), env.agent_infos())
    proxy.assert_untrained()
    with pytest.raises(AssertionError, match='never'):
        proxy.observe(None)
    with pytest.raises(AssertionError, match='never'):
        proxy.train_block()


@pytest.mark.parametrize('m,expected_mac', [(10,9664),(15,12224)])
def test_dyna_dense_mac_excludes_model(m, expected_mac):
    _, env, _ = make(m)
    full_settings = {**V1['settings'], 'project_readouts':False, 'observation_scaling':'sqrt_d', 'semantic_guard':False}
    agent = Controller('dyna_esn_B', env, 71, full_settings)
    desc = architecture(agent, env._observations().shape[1])
    assert desc['dense_macs_per_vt'] == expected_mac
    assert desc['inference_weights'] == desc['q_trainable'] + desc['q_fixed']
    assert desc['model_trainable'] > 0 and not desc['model_used_for_inference']
    # Poison only the model, proving policy decisions have no model dependency.
    agent.eval_mode = True
    obs, infos = env._observations(), env.agent_infos()
    first = agent.select_actions(obs, infos)
    agent.reset_episode()
    agent.policy.we.fill(np.nan)
    agent.policy.ein.fill(np.nan)
    agent.policy.erec.fill(np.nan)
    np.testing.assert_array_equal(first, agent.select_actions(obs, infos))


def test_paired_cost_identical_sequence_alternates_and_restores(monkeypatch):
    c, env, agent = make()
    v4.collect_block(env, agent, 8)
    ecfg = {**CFG['efficiency'], 'state_pool_slots':10, 'warmup_repetitions':2, 'measured_repetitions':8}
    pool = state_pool(c, ecfg)
    assert pool[2] == state_pool(c, ecfg)[2]
    proxy = ArchitectureProxy(pool[0], 1)
    monkeypatch.setattr(proxy.policy, 'observe_batch', lambda *a,**k:pytest.fail('ESN trained'))
    monkeypatch.setattr(proxy.policy.optimizer, 'step', lambda *a,**k:pytest.fail('ESN trained'))
    before = (agent.runtime_hash(), proxy.runtime_hash())
    result = paired_cost(agent, proxy, pool, ecfg, dyna_weight_source='unit_only')
    assert (agent.runtime_hash(), proxy.runtime_hash()) == before
    assert result['rows'][0]['input_sequence_hash'] == result['rows'][1]['input_sequence_hash']
    assert result['first_two_orders'][0] == list(reversed(result['first_two_orders'][1]))
    assert all(r['local_decision']['repetitions'] == 8 for r in result['rows'])
    assert all(r['local_decision']['p95_ms'] >= r['policy_only']['p95_ms'] for r in result['rows'])
    assert result['esn_gradient_updates'] == result['esn_training_joint_slots'] == 0


def small_context():
    cfg = copy.deepcopy(CFG)
    cfg.update(training_slots=16, block_slots=8, checkpoint_slots=8, validation_at=[0,8,16],
        validation_seeds=[821], validation_warmup=2, validation_scored=6,
        stability=dict(points=[0,8,16], goodput_relative_range_max=.05, plr_absolute_range_max=.05))
    cfg['final_evaluation'].update(episodes=2, episode_indices=[0,1], scored_slots=8, trace_slots=8)
    return dict(config=cfg, signature='unit', settings=settings(), cases=[('unit',case())])


def test_v5_only_dyna_and_resume_missing_eval(tmp_path, monkeypatch):
    ctx = small_context()
    with pytest.raises(ValueError, match='whitelist'):
        engine.train_task(ctx, tmp_path, 'unit', case(), 71, 'proposed_esn_ddqn')
    with pytest.raises(ValueError, match='whitelist'):
        engine.train_task(ctx, tmp_path, 'unit', case(), 71, 'ddqn_no_esn')
    real, interrupted = engine.ensure_evaluation, False
    def interrupt(ctx, directory, agent, c, phase):
        nonlocal interrupted
        if agent.env_steps == 8 and not interrupted:
            interrupted = True
            raise RuntimeError('unit interruption after checkpoint')
        return real(ctx, directory, agent, c, phase)
    monkeypatch.setattr(engine, 'ensure_evaluation', interrupt)
    with pytest.raises(RuntimeError, match='interruption'):
        engine.train_task(ctx, tmp_path, 'unit', case(), 71)
    monkeypatch.setattr(engine, 'ensure_evaluation', real)
    result = engine.train_task(ctx, tmp_path, 'unit', case(), 71)
    directory = tmp_path / 'tasks' / result['task']
    final = base.read_json(directory / 'final_evaluation.json')
    assert result['training_joint_slots'] == 16
    assert all(r['warmup_slots'] == 0 for r in final['episodes'])
    assert not (directory / 'active.pkl.gz').exists()
    monkeypatch.setattr(v4, 'collect_block', lambda *a,**k:pytest.fail('completed task retrained'))
    assert engine.train_task(ctx, tmp_path, 'unit', case(), 71) == result
    with (directory / 'final_evaluation.json').open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError, match='artifact'):
        engine.train_task(ctx, tmp_path, 'unit', case(), 71)


def test_old_table_every_cell_preserved():
    old = engine.read_csv(engine.TABLE)
    reviewed = engine.historical_review([])
    assert len(reviewed) == len(old) == 20
    for original, row in zip(old, reviewed):
        assert all(row[key] == value for key,value in original.items())
        assert row['row_origin'] == 'historical_unchanged'


def test_roots_protect_v4_and_paper_table(tmp_path):
    ctx = dict(sources={})
    for protected in [ROOT / base.read_json(v4.CONFIG)['result_root'], engine.TABLE.parent]:
        with pytest.raises(ValueError, match='protected'):
            engine.validate_roots(ctx, protected, tmp_path / 'pf')
