import numpy as np


POINTS = [dict(point_id=f'reference_120_x{k}', source_condition='high120_reference', factor=k)
          for k in [1, 2, 4]]


def compare_replay(old, result):
    matched = 0
    for key, value in old.items():
        if key in result and isinstance(value, (int, float)) and not isinstance(value, bool) and key != 'wall_seconds':
            if not np.isclose(value, result[key], rtol=1e-10, atol=1e-10, equal_nan=True):
                raise AssertionError(f'Parent numeric replay differs: {key}')
            matched += 1
    for key in ['behavior_hashes', 'executed_action_hash', 'frozen_parameter_hash', 'physical_hash']:
        if old[key] != result[key]:
            raise AssertionError(f'Parent replay differs: {key}')
    return matched
