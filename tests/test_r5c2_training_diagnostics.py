import numpy as np
import pytest
import torch

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, environment_config
from cvn_rl.experiments.r5c2_v2.physics import generate
from cvn_rl.experiments.r5c2_v2.protocol import ROOT, read_json
from cvn_rl.experiments.r5c2_training_diagnostics.engine import state_hash, load_checkpoint, save_checkpoint
from cvn_rl.experiments.r5c2_training_diagnostics.instrumentation import Behavior, DiagnosticAgent
from cvn_rl.experiments.r5c2_training_diagnostics.protocol import tasks, digest


@pytest.fixture
def entry():
    torch.set_num_threads(4)
    return read_json(ROOT / 'configs/r2_r05c02_dqi_sensitivity_v2.json')


def run_training(entry, instrument):
    b = generate(entry, 9, 96, 10, 'unit')
    env = PhysicalAccessEnv(b.trace(), environment_config(entry, False, 20.), b)
    if instrument:
        agent = DiagnosticAgent(entry['agent'], 10, 10, 2, **entry['agent_settings'])
    else:
        agent = create_shared_agent(entry['agent'], 10, 10, 2, entry['agent_settings'])
    obs, infos = env.reset()
    agent.reset_episode()
    actions_all, rewards_all = [], []
    for _ in range(b.slots):
        backlog = np.array([bool(q) for q in env.queues])
        actions = agent.select_actions(obs, infos)
        nxt, reward, done, record = env.step(actions)
        ni = env.agent_infos()
        agent.observe_batch(obs, actions, reward, nxt, done, infos, ni)
        if instrument:
            Behavior().add(env, obs, infos, actions, reward, record, backlog)
        actions_all.append(actions.copy())
        rewards_all.append(reward.copy())
        obs, infos = nxt, ni
    return agent, np.asarray(actions_all), np.asarray(rewards_all)


def test_logging_preserves_actions_weights_replay_rng_and_optimizer(entry):
    plain, acts, rewards = run_training(entry, False)
    observed, acts2, rewards2 = run_training(entry, True)
    np.testing.assert_array_equal(acts, acts2)
    np.testing.assert_array_equal(rewards, rewards2)
    assert state_hash(plain) == state_hash(observed)
    assert plain.rng.bit_generator.state == observed.rng.bit_generator.state
    assert plain.env_steps == observed.env_steps == 96
    assert len(plain.replay) == len(observed.replay) == 960
    assert observed.update_count == 21
    assert observed.last_update['td_loss'] >= 0
    for a, b in zip(plain.optimizer.state.values(), observed.optimizer.state.values()):
        for name in a:
            torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    observed.close()


def test_80_tasks_and_factor_axes_are_independent():
    c = read_json(ROOT / 'configs/r2_r05c02_training_diagnosis_v1.json')
    rows = tasks(c)
    assert len(rows) == len({t['task_id'] for t in rows}) == 80
    assert len([t for t in rows if t['arm'] == 'A']) == 50
    assert len([t for t in rows if t['arm'] == 'B']) == 10
    for p in range(1, 6):
        assert {t['train_trace_seed'] for t in rows if t['arm'] == 'A' and t['policy_seed'] == p} == set(range(1, 6))


def test_cqi_scaling_only_changes_observation_not_physical_outcome(entry):
    b = generate(entry, 5, 50, 10, 'unit')
    envs = [PhysicalAccessEnv(b.trace(), environment_config(entry, False, ref), b) for ref in (.798, 30.)]
    observations = [e.reset()[0] for e in envs]
    for _ in range(50):
        infos = [e.agent_infos() for e in envs]
        for i in range(10):
            np.testing.assert_array_equal(infos[0][i]['action_mask'], infos[1][i]['action_mask'])
        actions = np.array([np.flatnonzero(x['action_mask'])[1] if np.sum(x['action_mask']) > 1 else 0 for x in infos[0]])
        results = [e.step(actions) for e in envs]
        np.testing.assert_array_equal(results[0][1], results[1][1])
        for name in ('served_bits', 'actual_interference_mw', 'transmit_power_mw', 'packet_dropped', 'queue_lengths'):
            np.testing.assert_array_equal(results[0][3][name], results[1][3][name])
        left, right = results[0][0], results[1][0]
        np.testing.assert_array_equal(left[:, :20], right[:, :20])
        np.testing.assert_array_equal(left[:, 30:], right[:, 30:])
    assert np.any(left[:, 20:30] != right[:, 20:30])


def test_seed_separation_and_initialization(entry):
    a = generate(entry, 1, 5, 10, 'unit')
    b = generate(entry, 2, 5, 10, 'unit')
    assert a.physical_hash() != b.physical_hash()
    assert a.physical_hash() == generate(entry, 1, 5, 10, 'unit').physical_hash()
    fingerprints = []
    for bundle in (a, b):
        obs = PhysicalAccessEnv(bundle.trace(), environment_config(entry, False, 20), bundle).reset()[0]
        agent = create_shared_agent(entry['agent'], 10, 10, 3, entry['agent_settings'])
        agent._ensure_initialized(obs)
        fingerprints.append(state_hash(agent))
    assert fingerprints[0] == fingerprints[1]


def test_episode_reset_keeps_global_budget_and_learning_state(entry):
    agent = create_shared_agent(entry['agent'], 10, 10, 2, entry['agent_settings'])
    for seed in (11, 12):
        b = generate(entry, seed, 20, 10, 'unit')
        env = PhysicalAccessEnv(b.trace(), environment_config(entry, False, 20), b)
        obs, infos = env.reset()
        steps, replay, epsilon = agent.env_steps, len(agent.replay), agent._epsilon()
        before = state_hash(agent) if agent.q_net is not None else None
        agent.reset_episode()
        if before:
            assert state_hash(agent) == before
            assert not agent.reservoir_states.any()
        assert (agent.env_steps, len(agent.replay), agent._epsilon()) == (steps, replay, epsilon)
        for _ in range(20):
            acts = agent.select_actions(obs, infos)
            nxt, rew, done, _ = env.step(acts)
            ni = env.agent_infos()
            agent.observe_batch(obs, acts, rew, nxt, done, infos, ni)
            obs, infos = nxt, ni
        assert agent.replay.data[-1].done
    assert agent.env_steps == 40 and len(agent.replay) == 400


def test_checkpoint_rejects_wrong_scaler(entry, tmp_path):
    config = read_json(ROOT / 'configs/r2_r05c02_training_diagnosis_v1.json')
    task = tasks(config)[0]
    ctx = dict(config=config, formal={'entry': entry}, prepared={'signature': 'unit',
               'references': {'original_t00': .798, 'raw_link_q95': 30.}, 'observation_hash': 'unit'})
    agent = create_shared_agent(entry['agent'], 10, 10, 1, entry['agent_settings'])
    agent._ensure_initialized(np.zeros((10, 90), np.float32))
    path = tmp_path / 'policy.pt'
    cp = save_checkpoint(ctx, task, agent, path)
    restored = load_checkpoint(ctx, task, path, cp['file_sha256'])
    assert state_hash(agent) == state_hash(restored)
    wrong = {**task, 'cqi_reference_kind': 'raw_link_q95'}
    with pytest.raises(ValueError, match='scaler'):
        load_checkpoint(ctx, wrong, path, cp['file_sha256'])


def test_causal_cache_source_and_history_boundaries():
    from cvn_rl.experiments.r5c2_v2.guidance import held_reports
    class Bundle:
        slots = 220
        arrays = {'rho': np.ones((220, 10)), 'report_mask': np.ones((220, 10, 10), bool)}
    source, rho, age = held_reports(Bundle(), 10)
    assert (source[:200] == -1).all()
    assert (source[200:210] == 200).all()
    assert (age[200:210, 0] == np.arange(10)).all()
    assert (source[210:] == 210).all()
    assert (source[source >= 0] - 1 < np.broadcast_to(np.arange(220)[:, None], source.shape)[source >= 0]).all()


def test_decomposition_keeps_crossed_axes():
    from cvn_rl.experiments.r5c2_training_diagnostics.analysis import decomposition
    a = np.arange(5)[:, None] + np.zeros((5, 5))
    assert decomposition(a)['fractions']['policy_seed'] == 1
    assert decomposition(a.T)['fractions']['train_trace'] == 1
