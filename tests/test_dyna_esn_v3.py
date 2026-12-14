"""Exact sample/batch controls, RNG isolation, causal masks and recovery."""
import copy
from pathlib import Path

import numpy as np
import pytest

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.experiments.dyna_esn_v2 import engine as previous
from cvn_rl.experiments.dyna_esn_v3 import agent as core
from cvn_rl.experiments.dyna_esn_v3 import engine
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv

ROOT = Path(__file__).resolve().parents[1]
V1 = base.read_json(base.CONFIG)
V2 = base.read_json(previous.CONFIG)
CFG = base.read_json(engine.CONFIG)
FROZEN = base.read_json(ROOT / V1['historical_run'] / 'config.frozen.json')


def case(m=10):
    scenario = next(row for row in FROZEN['scenarios'] if row['num_channels'] == m)
    return {**copy.deepcopy(FROZEN), **copy.deepcopy({k: v for k, v in scenario.items() if k != 'name'})}


def settings(**overrides):
    return {**V1['settings'], **V2['variants']['readout_free'], 'hidden_size': 8,
            'block_slots': 8, 'epochs': 2, 'batch_size': 32, **overrides}


def make(m=10, seed=19, slots=24, **overrides):
    c = case(m)
    env = MultiVehicleAccessEnv(base.trace(c, seed, slots, 'unit_v3'), c)
    env.reset()
    system = core.PairedDynaSystem(m, 10, seed, env.state_features, settings(**overrides), env.action_mask_thresholds)
    return c, env, system


@pytest.mark.parametrize('numerical,semantic', [
    ([False, False], [True, False]), ([True, True], [False, False]),
    ([True, False, True], [True, True, True]), ([True] * 8, [True, False] * 4)])
def test_exact_selector_cardinality_subsets_and_no_replacement(numerical, semantic):
    numerical, semantic = np.asarray(numerical), np.asarray(semantic)
    selected, random = core.selected_sets(numerical, semantic, np.random.default_rng(41))
    assert len(selected) == len(random) == np.sum(numerical & semantic)
    assert np.unique(random).size == len(random)
    assert numerical[random].all() and (numerical & semantic)[selected].all()
    if len(selected) == numerical.sum():
        np.testing.assert_array_equal(selected, random)


def test_random_members_are_not_semantically_filtered():
    numerical = np.ones(12, dtype=bool)
    semantic = np.array([True, True] + [False] * 10)
    observed_wrong = 0
    members = set()
    for seed in range(32):
        _, selected = core.selected_sets(numerical, semantic, np.random.default_rng(seed))
        observed_wrong += int((~semantic[selected]).sum())
        members.update(selected.tolist())
    assert observed_wrong > 0 and len(members) == 12


def test_actual_minibatches_and_optimizer_steps_are_paired(monkeypatch):
    _, env, system = make(epochs=2, tau=100)
    previous.collect(env, system, 8)
    calls = {role: [] for role in core.ROLES}
    original = core.q_loss_gradient

    def record(w, hidden, actions, targets):
        role = next(role for role, branch in system.branches.items() if branch.wq is w)
        calls[role].append((hidden.copy(), actions.copy(), targets.copy()))
        return original(w, hidden, actions, targets)

    monkeypatch.setattr(core, 'q_loss_gradient', record)
    diag = system.train_block()
    engine.inspect_matching(diag)
    real_sizes = [size for row in diag['epoch_matching'] for size in row['real_batch_sizes']]
    aug_sizes = [size for row in diag['epoch_matching'] for size in row['augmented_batch_sizes']]
    assert len(real_sizes) == 6
    for index, (nr, na) in enumerate(zip(real_sizes, aug_sizes)):
        ro, sem, random = (calls[role][index] for role in core.ROLES)
        assert ro[0].shape[0] == nr
        assert sem[0].shape[0] == random[0].shape[0] == nr + na
        for column in range(3):
            np.testing.assert_array_equal(ro[column], sem[column][:nr])
            np.testing.assert_array_equal(ro[column], random[column][:nr])
    assert {b.optimizer.t for b in system.branches.values()} == {6}
    assert {b.real_presentations for b in system.branches.values()} == {160}
    assert system.branches['real_only'].model_presentations == 0
    assert system.branches['semantic'].model_presentations == system.branches['random_equal'].model_presentations


@pytest.mark.parametrize('m', [10, 15])
def test_zero_quota_is_exactly_real_only_and_live_state_is_not_polluted(m):
    _, env, system = make(m=m, tau=-1)
    previous.collect(env, system, 8)
    hq, he = system.hq.copy(), system.he.copy()
    behavior, fixed = system.behavior_hash(), system.fixed_hash()
    diag = system.train_block()
    branches = list(system.branches.values())
    for other in branches[1:]:
        np.testing.assert_array_equal(other.wq, branches[0].wq)
        np.testing.assert_array_equal(other.optimizer.m, branches[0].optimizer.m)
        np.testing.assert_array_equal(other.optimizer.v, branches[0].optimizer.v)
        assert other.optimizer.t == branches[0].optimizer.t
    assert all(row['quota'] == 0 for row in diag['epoch_matching'])
    assert diag['branches']['semantic']['retained'] == 0
    np.testing.assert_array_equal(hq, system.hq)
    np.testing.assert_array_equal(he, system.he)
    assert system.behavior_hash() == behavior and system.fixed_hash() == fixed


def test_selector_rng_cannot_change_collector_model_or_semantic_branch():
    c, env_a, a = make(tau=100)
    env_b = MultiVehicleAccessEnv(env_a.trace, c)
    env_b.reset()
    b = a.clone()
    b.selector_rng = np.random.default_rng(123987)
    for _ in range(2):
        previous.collect(env_a, a, 8)
        previous.collect(env_b, b, 8)
        np.testing.assert_array_equal(a.hq, b.hq)
        np.testing.assert_array_equal(a.he, b.he)
        da, db = a.train_block(), b.train_block()
        np.testing.assert_array_equal(a.we, b.we)
        np.testing.assert_array_equal(a.e_optimizer.m, b.e_optimizer.m)
        for role in ('real_only', 'semantic'):
            np.testing.assert_array_equal(a.branches[role].wq, b.branches[role].wq)
        assert a.rng.bit_generator.state == b.rng.bit_generator.state
        assert [r['real_order_sha'] for r in da['epoch_matching']] == [r['real_order_sha'] for r in db['epoch_matching']]
        assert da['common_data_sha'] == db['common_data_sha']


def test_preupdate_prediction_and_random_td_keep_their_predicted_masks(monkeypatch):
    _, env, system = make(tau=100, epochs=1)
    previous.collect(env, system, 8)
    data = {k: np.concatenate([r[k] for r in system.buffer]) for k in system.buffer[0]}
    labels = np.column_stack([data['next_encoded'], data['rewards']])
    raw = data['model_hidden'] @ system.we.T
    pred = raw.copy()
    pred[:, :system.d] = system.codec.project_prediction(raw[:, :system.d], data['current_obs'])
    pred[:, -1] = np.clip(raw[:, -1], -1, 1)
    _, numerical, semantic, _, masks = system.classify(pred, labels, data['next_mask'])
    selected, random = core.selected_sets(numerical, semantic, copy.deepcopy(system.selector_rng))
    assert len(random) and np.any(masks[random] != data['next_mask'][random])
    expected_weight_sha = core.array_hash(system.we)
    calls = []
    original = core.target_max

    def record(w, hidden, masks, *args):
        calls.append((w, masks.copy()))
        return original(w, hidden, masks, *args)

    monkeypatch.setattr(core, 'target_max', record)
    diag = system.train_block()
    assert diag['epoch_matching'][0]['model_preupdate_sha'] == expected_weight_sha
    assert diag['epoch_matching'][0]['semantic_selected_sha'] == core.array_hash(selected)
    assert diag['epoch_matching'][0]['random_selected_sha'] == core.array_hash(random)
    random_calls = [mask for target, mask in calls if target is system.branches['random_equal'].target]
    assert len(random_calls) == 2
    np.testing.assert_array_equal(random_calls[0], data['next_mask'])
    np.testing.assert_array_equal(random_calls[1], masks[random])


def test_per_vehicle_history_permutation():
    _, env, a = make()
    b = a.clone()
    a.eval_mode = b.eval_mode = True
    obs, infos = env._observations(), env.agent_infos()
    order = np.arange(10)[::-1]
    a.select_actions(obs, infos)
    b.select_actions(obs[order], [infos[i] for i in order])
    np.testing.assert_array_equal(a.hq[order], b.hq)


def test_full_system_checkpoint_resume_and_branch_evaluation(tmp_path):
    c, env, a = make()
    previous.collect(env, a, 8)
    a.train_block()
    path = tmp_path / 'latest.pkl'
    base.save_checkpoint(path, a, env, 'unit-v3', 2.)
    other = MultiVehicleAccessEnv(env.trace, c)
    other.reset()
    b, seconds = base.load_checkpoint(path, other, 'unit-v3')
    assert a.runtime_hash() == b.runtime_hash() and seconds == 2.
    previous.reconcile_block(tmp_path, b)
    for actor, simulation in ((a, env), (b, other)):
        previous.collect(simulation, actor, 8)
        actor.train_block()
    assert a.parameter_hash() == b.parameter_hash()
    assert a.selector_rng.bit_generator.state == b.selector_rng.bit_generator.state
    assert a.q_batch_rng.bit_generator.state == b.q_batch_rng.bit_generator.state
    before = b.runtime_hash()
    for role in core.ROLES:
        result = engine.evaluate_branch(b, role, c, CFG, seeds=[1107], slots=20, warmup=5, split='v3_unit_eval')
        assert result['system_runtime_unchanged']
        assert not any(key.startswith('accepted') for key in result['metrics'])
        assert result['metrics']['slots'] == 15
        row = result['episodes'][0]
        assert row['initial_inventory'] + row['generated_packets'] - row['dropped_packets'] - row['completed_packets'] == row['final_inventory']
    assert before == b.runtime_hash()


def test_output_path_protection():
    ctx = dict(sources={'src/cvn_rl/experiments/dyna_esn_v3/agent.py': 'frozen'})
    run, pf = ROOT / CFG['result_root'], ROOT / CFG['preflight_root']
    engine.validate_output_roots(ctx, run, pf)
    with pytest.raises(ValueError, match='v2'):
        engine.validate_output_roots(ctx, ROOT / V2['result_root'] / 'empty_child', pf)
    with pytest.raises(ValueError, match='protected'):
        engine.validate_output_roots(ctx, ROOT / V1['result_root'], pf)
    with pytest.raises(ValueError, match='nonoverlapping'):
        engine.validate_output_roots(ctx, run, run / 'preflight')


def test_orchestrator_resume_missing_final_branch_evaluation_and_skip(tmp_path, monkeypatch):
    cfg = copy.deepcopy(CFG)
    cfg.update(training_seeds=[31], training_slots=16, evaluation_at=[0, 8, 16],
               evaluation_trace_seeds=[1117], evaluation_warmup_slots=2, evaluation_scored_slots=6)
    cfg['resources'] = {k: 0 if k.startswith('minimum_') else v for k, v in cfg['resources'].items()}
    ctx = dict(config=cfg, settings=settings(epochs=1), cases=[('unit', case())], sources={}, signature='v3-unit')
    monkeypatch.setattr(engine, 'context', lambda: ctx)
    monkeypatch.setattr(engine, 'verify', lambda *args: dict(passed=True))
    result = engine.run(ctx, tmp_path, tmp_path)
    assert result['completed_tasks'] == 1 and result['completed_policies'] == 3
    directory = tmp_path / 'streams' / engine.stream_name('unit', 31)
    cp_sha = base.sha(directory / 'final_system.pkl')
    engine.run(ctx, tmp_path, tmp_path)
    assert base.sha(directory / 'final_system.pkl') == cp_sha
    (directory / 'stream_complete.json').unlink()
    (directory / 'evaluation_random_equal_00016.json').unlink()
    (directory / 'blocks/002.json').unlink()
    engine.run(ctx, tmp_path, tmp_path)
    assert (directory / 'evaluation_random_equal_00016.json').exists()
    assert (directory / 'blocks/002.json').exists()
    assert len(list((directory / 'blocks').glob('*.json'))) == 2
    base.write_json(tmp_path / 'run_identity.json', dict(signature='drift'))
    with pytest.raises(ValueError, match='different source'):
        engine.run(ctx, tmp_path, tmp_path)
