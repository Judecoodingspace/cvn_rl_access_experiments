from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry
from cvn_rl.simulation.revision_scenarios import observation_variant

POINTS = [dict(point_id=f'gain_bias_{sign}{value}_db_120', source_condition='high120_reference', factor=1,
               observation_changes=dict(estimated_gain_bias_db=(-value if sign=='minus' else value)))
          for sign in ['minus','plus'] for value in [3,6]] + [
          dict(point_id=f'position_sigma_{value}_m_120',source_condition='high120_reference',factor=1,
               observation_changes=dict(position_error_std_m=value)) for value in [5,20]]


def perturb(base, entry, changes):
    if set(changes)-{'estimated_gain_bias_db','position_error_std_m'}:
        raise ValueError('Only declared observation sensitivity is allowed')
    return observation_variant(base,entry,changes)[0]
