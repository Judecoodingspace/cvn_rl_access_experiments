from dataclasses import asdict, replace
import copy
from pathlib import Path
import sys
import uuid
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from cvn_rl.experiments.r5c2_backbones import engine
from cvn_rl.experiments.r5c2_backbones.protocol import CONFIG, read_json, tasks, cores, signed_write, writer_lock, runtime, file_hash
from cvn_rl.experiments.r5c2_backbones.inputs import make_env
from cvn_rl.experiments.r5c2_v2.physics import generate


@pytest.fixture(scope='module')
def data():
    first = read_json(ROOT/'results/revision_round2/r2_r05c02_dqi_sensitivity_v2/resolved_protocol.json')
    b = generate(first['entry'], 921501, 600, 10, 'extension_unit')
    trace = b.trace(); trace.theta[:] = .5; trace.fresh_dqi[:] = np.linspace(.1, .9, 10)
    trace.dqi_source_slot[:] = 0
    return first, b, trace


@pytest.fixture
def ctx(data):
    first, b, trace = data
    root = ROOT/'tmp'/('first_backbone_unit_'+uuid.uuid4().hex); root.mkdir(parents=True)
    source = ROOT/'results/revision_round2/r2_r05c02_dqi_sensitivity_v2'
    return {'config': read_json(ROOT/CONFIG), 'first': first, 'source': source,
            'models': read_json(source/'model_index.json'), 'input_signature': 'unit-input', 'signature': 'unit-only', 'root': root}


def task(backbone):
    return {'id': backbone+'_unit', 'backbone': backbone, 'seed': 3, 'condition_id': 'C00', 'target_id': 'T00', 'group': 'F'}


def learner(ctx, data, backbone):
    _, b, trace = data; env = make_env(ctx, 'C00', trace, b); x, i = env.reset()
    agent = engine.new_agent(ctx, task(backbone), x, 'cpu')
    return agent, env, x, i


def advance(agent, env, x, i, slots):
    acts = []
    for _ in range(slots):
        a = agent.select_actions(x, i); y, r, done, _ = env.step(a); ni = env.agent_infos()
        agent.observe_batch(x, a, r, y, done, i, ni); x, i = y, ni; acts.append(a)
    return x, i, np.stack(acts)


@pytest.mark.parametrize('backbone', ['lstm_ddqn', 'ddqn_no_esn'])
def test_actual_learning_and_isolated_evaluation(ctx, data, backbone):
    a, env, x, i = learner(ctx, data, backbone); before = engine.network_hash(a)
    x, i, _ = advance(a, env, x, i, 80)
    assert a.gradient_updates > 0 and engine.network_hash(a) != before
    other, env2, y, j = learner(ctx, data, backbone); y, j, _ = advance(other, env2, y, j, 80)
    memory = engine.tree_hash(asdict(a.snapshot_runtime_state())); replay = engine.replay_hash(a); seal = engine.seal(a)
    metrics, arrays = engine.evaluate_episode(ctx, a, task(backbone), data[1], data[2], warmup=100, scored=500)
    assert metrics['packet_count_conserved'] and metrics['packet_bits_conserved']
    assert arrays['action_indices'].shape == (500, 10)
    assert seal == engine.seal(a) and replay == engine.replay_hash(a)
    assert memory == engine.tree_hash(asdict(a.snapshot_runtime_state()))
    x, i, actions = advance(a, env, x, i, 24); y, j, expected = advance(other, env2, y, j, 24)
    np.testing.assert_array_equal(actions, expected)
    assert engine.network_hash(a) == engine.network_hash(other)


@pytest.mark.parametrize('backbone', ['lstm_ddqn', 'ddqn_no_esn'])
def test_checkpoint_readback_and_wrong_task_rejected(ctx, data, backbone):
    a, env, x, i = learner(ctx, data, backbone); advance(a, env, x, i, 80)
    folder = ctx['root']/'checkpoint'; engine.save_checkpoint(ctx, task(backbone), a, folder)
    loaded = engine.load_checkpoint(ctx, task(backbone), folder, 'cpu', expected_steps=80)
    assert engine.network_hash(a) == engine.network_hash(loaded)
    assert engine.tree_hash(asdict(a.snapshot_runtime_state())) == engine.tree_hash(asdict(loaded.snapshot_runtime_state()))
    wrong = {**task(backbone), 'group': 'P'}
    with pytest.raises(ValueError): engine.load_checkpoint(ctx, wrong, folder, 'cpu', 80)
    wrong = {**task(backbone), 'backbone': 'ddqn_no_esn' if backbone=='lstm_ddqn' else 'lstm_ddqn'}
    with pytest.raises(ValueError): engine.load_checkpoint(ctx, wrong, folder, 'cpu', 80)


@pytest.mark.parametrize('backbone', ['lstm_ddqn', 'ddqn_no_esn'])
def test_episode_reset_and_exception_restoration(ctx, data, backbone, monkeypatch):
    a, env, x, i = learner(ctx, data, backbone); advance(a, env, x, i, 80)
    first, arrays = engine.evaluate_episode(ctx, a, task(backbone), data[1], data[2], 100, 500)
    second, again = engine.evaluate_episode(ctx, a, task(backbone), data[1], data[2], 100, 500)
    np.testing.assert_array_equal(arrays['action_indices'], again['action_indices'])
    assert first == second
    memory = engine.tree_hash(asdict(a.snapshot_runtime_state())); rng = engine.tree_hash(engine.capture_rng())
    original = a.select_actions
    count = [0]
    def fail(*args):
        result = original(*args); count[0] += 1
        if count[0] == 10: raise RuntimeError('injected evaluation failure')
        return result
    monkeypatch.setattr(a, 'select_actions', fail)
    with pytest.raises(RuntimeError): engine.evaluate_episode(ctx, a, task(backbone), data[1], data[2], 100, 500)
    assert memory == engine.tree_hash(asdict(a.snapshot_runtime_state()))
    assert rng == engine.tree_hash(engine.capture_rng())


def test_first_round_budget_and_recipe(ctx):
    roster = tasks(ctx['config'])
    assert len(roster) == 200 and len(cores(ctx['config'])) == 30
    assert len({t['id'] for t in roster}) == 200
    assert len([t for t in roster if t['group']=='P']) == 10
    assert len([t for t in roster if t['group']=='F']) == 190
    for b in ['lstm_ddqn','ddqn_no_esn']:
        assert ctx['config']['agent_settings'][b]['learning_rate'] == .001


def test_freeze_missing_rejects_and_writer_lock(ctx):
    with pytest.raises(FileNotFoundError): engine.require_freeze(ctx, 'cpu')
    with writer_lock(ctx['root']):
        with pytest.raises((RuntimeError, BlockingIOError)): 
            with writer_lock(ctx['root']): pass


def test_freeze_requires_complete_gates_and_detects_tamper(ctx):
    ctx['tasks']=tasks(ctx['config'])
    signed_write(ctx['root']/'science_frozen.json',{'signature':ctx['signature'],'passed':True,
                 'gates':{},'runtime':runtime('cpu',ctx['config']['torch_threads']),'tasks':ctx['tasks']})
    with pytest.raises(ValueError): engine.require_freeze(ctx,'cpu')
    gates={}
    for name in ['prepared.json','task_manifest.json','validation.json','pilot.json']:
        signed_write(ctx['root']/name,{'signature':ctx['signature'],'passed':True,'files':{}})
        gates[name]=file_hash(ctx['root']/name)
    signed_write(ctx['root']/'science_frozen.json',{'signature':ctx['signature'],'passed':True,
                 'gates':gates,'runtime':runtime('cpu',ctx['config']['torch_threads']),'tasks':ctx['tasks']})
    engine.require_freeze(ctx,'cpu')
    (ctx['root']/'validation.json').write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError): engine.require_freeze(ctx,'cpu')


@pytest.mark.parametrize('backbone',['lstm_ddqn','ddqn_no_esn'])
def test_completed_marker_identity_and_artifacts(ctx,backbone):
    folder=ctx['root']/'completion';folder.mkdir();(folder/'artifact').write_text('unit-only',encoding='utf-8')
    signed_write(folder/'completed.json',{'signature':ctx['signature'],'task':task(backbone),'train_slots':30000,
                 'episodes':[{}]*5,'files':{'artifact':file_hash(folder/'artifact')}})
    result=engine.validate_completed(ctx,task(backbone),folder)
    assert result['train_slots']==30000
    with pytest.raises(ValueError): engine.validate_completed(ctx,{**task(backbone),'seed':4},folder)
    (folder/'artifact').write_text('changed',encoding='utf-8')
    with pytest.raises(ValueError): engine.validate_completed(ctx,task(backbone),folder)


def test_baseline_period_equivalence(ctx, data):
    b = data[1]; trace = data[2]
    other = replace(trace, fresh_dqi=np.full_like(trace.fresh_dqi, .999), dqi_age=np.full_like(trace.dqi_age, 500),
                    dqi_source_slot=np.full_like(trace.dqi_source_slot, 500))
    a = make_env(ctx, 'B00', trace, b); c = make_env(ctx, 'B00', other, b)
    x, i = a.reset(); y, j = c.reset()
    for _ in range(250):
        np.testing.assert_array_equal(x, y)
        acts = np.array([np.flatnonzero(info['action_mask'])[-1] for info in i])
        x, r, _, ra = a.step(acts); y, s, _, rb = c.step(acts)
        np.testing.assert_array_equal(r, s)
        for k in ['served_bits','pu_access_violation','packet_dropped','actual_interference_mw']:
            np.testing.assert_array_equal(ra[k], rb[k])
        i = a.agent_infos(); j = c.agent_infos()
        np.testing.assert_array_equal(np.stack([v['action_mask'] for v in i]), np.stack([v['action_mask'] for v in j]))
