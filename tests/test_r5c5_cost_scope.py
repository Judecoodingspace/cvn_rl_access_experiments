import copy
import pytest
from cvn_rl.experiments.r5c5_v1 import protocol,cost_scope


def config():return protocol.read_json(protocol.ROOT/cost_scope.CONFIG)


def test_light_scope_has_zero_training_and_no_full_cross():
    entry=config();rows=cost_scope.tasks(entry);counts=cost_scope.counts(entry)
    assert counts['new_rl_training']==counts['new_predictor_training']==counts['new_dataset_generation']==0
    assert counts['reused_profile_bundles']==counts['frozen_event_episodes']==36
    assert counts['new_real_checkpoint_backbones']==2 and counts['historical_rl_backbones']==8
    assert {row['kind'] for row in rows}=={'reuse_existing_profile','evaluate_frozen_episode','export_table'}


@pytest.mark.parametrize('field,value',[('allow_training',True),('allow_data_preparation',True),('episode_slots',30000),
    ('stack_delay_us',10000),('backbones',['proposed_esn_ddqn','dqn']),('warmup_slots',True)])
def test_scope_rejects_implicit_expansion(field,value):
    entry=config();entry[field]=value
    with pytest.raises(ValueError):cost_scope.validate(entry)


def test_new_space_plan_is_separate_from_retired_219million_slots():
    entry=config();base=protocol.read_json(protocol.ROOT/entry['base_physics_and_schema_config'])
    profiles={r['profiling_id']:r for r in protocol.profile_cases(base)}
    space=cost_scope.space_plan(entry,profiles)
    assert space['physical_slots']==72000 and space['vt_slots']==2160000
    assert space['new_label_data_bytes']==space['new_training_history_bytes']==0
    assert space['new_output_planning_bytes']<1024**3
    assert space['within_output_cap'] and not space['copy_parent_artifacts']
