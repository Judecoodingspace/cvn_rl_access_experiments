"""Paired Joint training views: preserve every non-VT-PU-error physical component."""
import numpy as np

from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry, information_changes
from cvn_rl.experiments.vt_pu_robustness_v1.guidance import FIELDS, input_hash
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import calibrated_bundle
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import trace_with_cap
from cvn_rl.simulation.revision_physics import PhysicalBundle, generate
from cvn_rl.simulation.revision_physics_spec import array_hash
from cvn_rl.simulation.revision_scenarios import observation_variant, OBSERVATION_ARRAYS

CHANGED_ARRAYS = OBSERVATION_ARRAYS | {'gain_pu_true'}


def background_hash(bundle):
    return array_hash({k:v for k,v in bundle.arrays.items() if k not in CHANGED_ARRAYS})


def paired_joint(reference, entry, condition):
    joint_entry = world_entry(entry, condition)
    physical = generate(joint_entry, reference.seed, reference.slots,
                        reference.arrays['position_m'].shape[1], reference.split)
    for key in reference.arrays:
        if key != 'gain_pu_true':
            np.testing.assert_array_equal(physical.arrays[key], reference.arrays[key], err_msg=f'unpaired {key}')
    joint, resolved = observation_variant(physical, joint_entry, information_changes(condition))
    if background_hash(reference) != background_hash(joint) or input_hash(reference) != input_hash(joint):
        raise AssertionError('augmentation changed service/guidance background')
    return joint, resolved


def with_shared_guidance(bundle, arrays, parameters):
    tr=bundle.trace()
    for key in FIELDS:getattr(tr,key)[:]=arrays[key]
    calibrated,margins=calibrated_bundle(bundle,parameters)
    return calibrated,trace_with_cap(tr,calibrated),margins


def training_schedule(config,seed,pilot=False):
    conditions=config['augmentation_schedule'][str(seed)]
    limit=2 if pilot else 6
    return [dict(episode=i,seed=s,condition_id=cid) for i,(s,cid) in
            enumerate(zip(config['training_trace_seeds'],conditions))][:limit]
