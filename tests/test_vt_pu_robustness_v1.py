from copy import deepcopy
import json
import numpy as np
import pytest

from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json, file_hash
from cvn_rl.simulation.revision_scenarios import component_hashes, observation_variant
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, environment_config
from cvn_rl.experiments.vt_pu_robustness_v1 import execution
from cvn_rl.experiments.vt_pu_robustness_v1.protocol import (
    ROOT, DEFAULT_CONFIG, task_rows, signed_read, signed_write, verify_files,
)
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import (
    world, world_entry, ensure_view, load_view, observation_diagnostics,
)
from cvn_rl.experiments.vt_pu_robustness_v1.guidance import input_hash
from cvn_rl.experiments.vt_pu_robustness_v1.environment import RobustnessEnv
from cvn_rl.experiments.vt_pu_robustness_v1.metrics import rate, violation_counts
from cvn_rl.experiments.vt_pu_robustness_v1.analysis import paired_statistics


@pytest.fixture
def config():
    return read_json(ROOT / DEFAULT_CONFIG)


@pytest.fixture
def ctx(tmp_path, config):
    entry = read_json(ROOT / 'configs/r2_r05c02_dqi_sensitivity_v2.json')
    return dict(root=tmp_path, signature='unit-test-only', formal={'entry': entry},
                config={**config, 'warmup_slots': 30, 'scored_slots': 210},
                prepared={'references': {'raw_link_q95': 49.74780576532864}})


def test_approved_task_matrix_and_world_sharing(config):
    rows = task_rows(config)
    assert len(rows) == 2375 and len({r['task_id'] for r in rows}) == 2375
    assert len({world(c) for c in config['conditions']}) == 6
    assert sum(c['speed_kmh'] == 60 for c in config['conditions']) == 16
    assert sum(c['speed_kmh'] == 120 for c in config['conditions']) == 3
    for name in {r['condition_id'] for r in rows}:
        pairs = {(r['policy_seed'], r['evaluation_seed']) for r in rows if r['condition_id'] == name}
        assert pairs == {(p, e) for p in range(1, 6) for e in range(860101, 860126)}


@pytest.mark.parametrize('sigma', [5, 20])
def test_position_uniform_cam_clock_bounds_and_hold(ctx, sigma):
    entry = world_entry(ctx['formal']['entry'], {'speed_kmh': 60, 'changes': {}})
    b = generate(entry, 101, 350, 10, 'unit')
    v, _ = observation_variant(b, entry, {'position_error_std_m': sigma})
    a = v.arrays; source = a['cam_source_slot']
    err = a['reported_position_m'] - a['position_m'][source]
    assert np.max(np.abs(err[:, :, :2])) <= np.sqrt(3) * sigma
    np.testing.assert_array_equal(err[:, :, 2], 0)
    np.testing.assert_array_equal(a['reported_position_m'][0], a['reported_position_m'][99])
    assert not np.array_equal(err[0, :, :2], err[100, :, :2])
    assert component_hashes(b)['truth_hash'] == component_hashes(v)['truth_hash']
    assert component_hashes(b)['exogenous_hash'] == component_hashes(v)['exogenous_hash']


@pytest.mark.parametrize('delay', [0, 50, 100])
def test_effective_cam_age_and_registered_initial_report(ctx, delay):
    entry = world_entry(ctx['formal']['entry'], {'speed_kmh': 60, 'changes': {}})
    b = generate(entry, 102, 350, 10, 'unit')
    v, _ = observation_variant(b, entry, {'additional_report_delay_slots': delay})
    a = v.arrays; first = 100 + delay
    assert a['cam_source_slot'][0] == 0
    assert a['cam_source_slot'][first - 1] == 0
    assert a['cam_source_slot'][first] == 100
    d = observation_diagnostics(v)
    assert d['effective_cam_age_ms'][first] == delay
    assert d['cap_age_slots'][first + 9] == 9
    assert d['effective_cam_age_ms'][first + 9] == delay + 9


@pytest.mark.parametrize('bias', [-6, -3, 3, 6])
def test_bias_linear_gain_cap_direction_and_saturation(ctx, bias):
    entry = world_entry(ctx['formal']['entry'], {'speed_kmh': 60, 'changes': {}})
    b = generate(entry, 103, 240, 10, 'unit')
    v, changed = observation_variant(b, entry, {'estimated_gain_bias_db': bias})
    np.testing.assert_allclose(v.arrays['gain_pu_estimated'], b.arrays['gain_pu_estimated'] * 10**(bias/10))
    pmax = entry['physics']['p_max_mw']; k = changed['physics']['protection_margin']
    expected = np.minimum(pmax, v.arrays['pu_tolerance_mw'][:, None, :] / (k * v.arrays['gain_pu_estimated']))
    np.testing.assert_allclose(v.arrays['cap_mw'], expected)
    assert np.all(v.arrays['cap_mw'] >= b.arrays['cap_mw']) if bias < 0 else np.all(v.arrays['cap_mw'] <= b.arrays['cap_mw'])
    assert input_hash(v) == input_hash(b)


@pytest.mark.parametrize('name', ['vt_pu_shadow_sigma_6_db', 'vt_pu_rayleigh', 'joint_margin_4', 'high120_joint_margin_4'])
def test_cache_true_link_isolation_joint_and_parent_identity(ctx, name):
    c = next(c for c in ctx['config']['conditions'] if c['condition_id'] == name)
    v, meta = ensure_view(ctx, c, 104)
    reloaded = load_view(ctx, c, 104)
    assert component_hashes(v) == component_hashes(reloaded)
    reference = {'condition_id': 'reference', 'speed_kmh': c['speed_kmh'], 'changes': {}}
    b, _ = ensure_view(ctx, reference, 104)
    assert input_hash(v) == input_hash(b)
    assert not np.array_equal(v.arrays['gain_pu_true'], b.arrays['gain_pu_true'])
    assert meta['entry']['physics']['speed_kmh'] == c['speed_kmh']
    if 'joint' in name:
        assert meta['entry']['physics']['protection_margin'] == 4
        assert meta['entry']['physics']['position_error_std_m'] == 20
        assert meta['entry']['physics']['additional_report_delay_slots'] == 100
        assert meta['entry']['physics']['link_overrides']['vt_pu'] == {'shadow_sigma_db': 6, 'small_scale_fading': 'rayleigh'}
    else:
        np.testing.assert_array_equal(b.arrays['cap_mw'], v.arrays['cap_mw'])
    # Mutation cannot be reused as completed cache.
    path = ctx['root'] / 'formal/views' / name / 'eval104/observation.npz'
    with path.open('ab') as f: f.write(b'changed')
    with pytest.raises(ValueError, match='mismatch'):
        load_view(ctx, c, 104)


def test_high_speed_recomputes_truth_preserves_frozen_normalizer(ctx):
    original = deepcopy(ctx['formal']['entry'])
    a = world_entry(original, {'speed_kmh': 60, 'changes': {}})
    b = world_entry(original, {'speed_kmh': 120, 'changes': {}})
    x = generate(a, 105, 240, 10, 'unit'); y = generate(b, 105, 240, 10, 'unit')
    assert original == ctx['formal']['entry']
    assert a['physics']['reference_max_speed_kmh'] == b['physics']['reference_max_speed_kmh']
    np.testing.assert_allclose(np.abs(y.arrays['velocity_m_s'][:, :, 0]), 120/3.6)
    assert not np.array_equal(x.arrays['gain_bs_true'], y.arrays['gain_bs_true'])
    assert input_hash(x) != input_hash(y)


def actions_for(infos):
    values = []
    for v, info in enumerate(infos):
        mask = info['action_mask']; wanted = 2 + 2*v
        values.append(wanted if mask[wanted] else np.flatnonzero(mask)[-1])
    return np.array(values)


def test_instrumentation_preserves_every_original_step_field_and_actual_power(ctx):
    entry = world_entry(ctx['formal']['entry'], {'speed_kmh': 60, 'changes': {}})
    b = generate(entry, 106, 240, 10, 'unit'); tr = b.trace()
    ec = environment_config(entry, False, 49.74780576532864)
    plain = PhysicalAccessEnv(tr, ec, b, 30); wrapped = RobustnessEnv(tr, ec, b, 30)
    x, infos = plain.reset(); y, wi = wrapped.reset(); np.testing.assert_array_equal(x, y)
    seen = 0
    for t in range(b.slots):
        actions = actions_for(infos)
        old = plain.step(actions); new = wrapped.step(actions)
        for i in [0, 1, 2]: np.testing.assert_array_equal(old[i], new[i])
        for k, value in old[3].items(): np.testing.assert_array_equal(value, new[3][k], err_msg=k)
        r = new[3]; expected = np.zeros(10)
        for v in np.flatnonzero(r['transmitted']):
            m = r['selected_channels'][v]
            expected[m] += r['transmit_power_mw'][v] * b.arrays['gain_pu_true'][t, v, m]
        np.testing.assert_allclose(r['actual_interference_mw'], expected)
        np.testing.assert_allclose(r['interference_ratio'], expected / b.arrays['pu_tolerance_mw'][t])
        seen += int(r['transmitted'].sum())
        infos = plain.agent_infos(); wi = wrapped.agent_infos()
        for p, w in zip(infos, wi): np.testing.assert_array_equal(p['action_mask'], w['action_mask'])
    assert seen > 0


def test_true_link_only_changes_interference_not_service_or_policy_inputs(ctx):
    entry = world_entry(ctx['formal']['entry'], {'speed_kmh': 60, 'changes': {}})
    altered = world_entry(ctx['formal']['entry'], {'speed_kmh': 60, 'changes': {'vt_pu_link_override': {'shadow_sigma_db': 6, 'small_scale_fading': 'rayleigh'}}})
    b = generate(entry, 107, 240, 10, 'unit'); c = generate(altered, 107, 240, 10, 'unit')
    ec = environment_config(entry, False, 49.74780576532864)
    p = RobustnessEnv(b.trace(), ec, b, 30); q = RobustnessEnv(c.trace(), ec, c, 30)
    x, infos = p.reset(); y, _ = q.reset(); np.testing.assert_array_equal(x, y)
    changed = False
    for _ in range(b.slots):
        actions = actions_for(infos); a = p.step(actions); z = q.step(actions)
        np.testing.assert_array_equal(a[0], z[0])
        for key in ['served_bits', 'queue_lengths', 'transmitted', 'transmit_power_mw', 'packet_dropped', 'packet_completed']:
            np.testing.assert_array_equal(a[3][key], z[3][key], err_msg=key)
        changed |= not np.array_equal(a[3]['actual_interference_mw'], z[3]['actual_interference_mw'])
        infos = p.agent_infos()
        for u, v in zip(infos, q.agent_infos()): np.testing.assert_array_equal(u['action_mask'], v['action_mask'])
    assert changed


def test_separate_overlay_access_underlay_protection_and_quiet_pu():
    r = dict(pu_busy_channels=np.array([1, 1, 1, 0], bool),
             pu_violation_per_channel=np.array([1, 0, 1, 0], bool),
             potential_interference_violation=np.array([1, 0, 1, 1], bool),
             ul_channel=np.array([1, 0, 0, 1], bool), ol_channel=np.array([0, 1, 1, 0], bool))
    assert violation_counts(r) == dict(ul_active_channel_slots=1, ol_active_channel_slots=2,
                                      ul_interference_count=1, ol_interference_count=1, ol_access_count=2,
                                      potential_interference_count=3, potential_ul_interference_count=2)
    assert rate(0, 0) is None and rate(0, 3) == 0 and rate(1, 4) == .25


class FixedAgent:
    input_dim = 77
    env_steps = 0
    replay = []
    parameter = 'unchanged'
    reset_count = 0
    def reset_episode(self): self.reset_count += 1
    def set_eval_mode(self, mode): assert mode is True
    def select_actions(self, obs, infos): return actions_for(infos)


def test_warmup_packet_ledger_reset_and_no_learning_guard(ctx, monkeypatch):
    entry = world_entry(ctx['formal']['entry'], {'speed_kmh': 60, 'changes': {}})
    b = generate(entry, 108, 240, 10, 'unit'); agent = FixedAgent()
    monkeypatch.setattr(execution, 'state_hash', lambda a: a.parameter)
    a = execution.evaluate_episode(ctx, agent, b, b.trace(), True)
    again = execution.evaluate_episode(ctx, agent, b, b.trace(), True)
    assert a['behavior_hashes'] == again['behavior_hashes'] and agent.reset_count == 2
    assert a['generated_packets'] + a['carry_in_packets'] == a['dropped_packets'] + a['completed_packets'] + a['carry_out_packets']
    assert a['scored_slots'] == 210 and a['channel_slots'] == 2100
    assert a['served_bits'] > 0 and a['evaluation_parameters_frozen']
    agent.env_steps = 1
    with pytest.raises(AssertionError, match='learned'):
        execution.evaluate_episode(ctx, agent, b, b.trace())


def test_completion_identity_and_content_corruption_are_rejected(ctx):
    path = ctx['root'] / 'completed.json'
    signed_write(path, ctx, {'passed': True, 'task_id': 'fixed'})
    assert signed_read(path, ctx)['task_id'] == 'fixed'
    with pytest.raises(ValueError, match='incompatible'):
        signed_read(path, {**ctx, 'signature': 'another-protocol'})
    data = read_json(path); data['task_id'] = 'changed'; path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='corrupt'): signed_read(path, ctx)
    with pytest.raises(ValueError, match='mismatch'): verify_files({str(path): '0'*64})


def test_paired_bootstrap_uses_shared_rows_columns_and_preserves_na():
    reference = np.arange(6, dtype=float).reshape(2, 3)
    matrix = reference + 7
    rs = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    cs = np.array([[0, 0, 2], [2, 2, 1], [0, 1, 2], [2, 1, 0]])
    s = paired_statistics(matrix, reference, rs, cs)
    assert s['delta'] == 7 and s['ci95_fixed_pool'] == [7, 7] and s['ci95_crossed'] == [7, 7]
    matrix[0, 0] = np.nan
    s = paired_statistics(matrix, reference, rs, cs)
    assert s['mean'] is None and s['delta'] is None and s['finite_episode_count'] == 5


def test_preflight_requires_all_original_metrics_not_metadata_counts():
    path = ROOT / 'results/revision_round2/r2_r05c02_training_diagnosis_v1/evaluation/D_C00_p1_x1/test_seen_step30000_E600100.json'
    old = read_json(path)
    metrics = {k: v for k, v in old.items() if k not in ['learning_step', 'eval_trace_seed', 'wall_seconds']}
    fields = execution.compare_original_metrics(metrics, old)
    assert len(fields) == 57 and 'learning_step' not in fields
    metrics.pop('goodput_mbps')
    with pytest.raises(AssertionError, match='not reproduced'): execution.compare_original_metrics(metrics, old)


def test_guidance_roundtrip_frozen_trace_metadata_and_wrong_input_rejection(ctx, monkeypatch):
    from cvn_rl.experiments.vt_pu_robustness_v1 import guidance
    ctx['model'] = {'model_sha256': 'a'*64}
    def fill_theta(bundle, trace, entry): trace.theta[:] = .2
    def fill_dqi(bundle, trace, predictor, period, changes, entry): trace.fresh_dqi[:] = .3
    monkeypatch.setattr(guidance, 'fill_theta', fill_theta)
    monkeypatch.setattr(guidance, 'fill_dqi', fill_dqi)
    guidance.ensure_guidance(ctx, 60, 109, object())
    c = {'condition_id': 'reference_60', 'speed_kmh': 60, 'changes': {}}
    b, _ = ensure_view(ctx, c, 109)
    tr = guidance.configure_trace(ctx, b, 60, 109)
    assert tr.dqi_model_id == 'T00_frozen' and tr.dqi_model_hash == 'a'*64
    np.testing.assert_array_equal(tr.theta, .2)
    np.testing.assert_array_equal(tr.fresh_dqi, .3)
    b.arrays['snr_db'][0, 0, 0] += 1
    with pytest.raises(ValueError, match='incompatible'): guidance.configure_trace(ctx, b, 60, 109)
