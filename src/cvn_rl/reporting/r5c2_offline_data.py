"""Read already-generated physical arrays for reports; no model/runtime imports."""
from types import SimpleNamespace

import numpy as np

from cvn_rl.experiments.r5c2_v2.protocol import array_hash, file_hash, read_json


def load_trace(item):
    """Return verified physical arrays; reports do not use the controller trace."""
    from pathlib import Path
    path = Path(item['path'])
    meta = read_json(path / 'manifest.json')
    if (meta['schema'] != 'r5c2_physical_v2'
            or meta['physical_hash'] != item['physical_hash']
            or file_hash(path / 'physical.npz') != meta['file_sha256']):
        raise ValueError('offline physical cache identity mismatch')
    with np.load(path / 'physical.npz', allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if array_hash(arrays) != meta['physical_hash']:
        raise ValueError('offline physical array content mismatch')
    return SimpleNamespace(arrays=arrays, slots=meta['slots'], future_slots=meta['future_slots'],
                           seed=meta['seed'], split=meta['split'], spec_hash=meta['spec_hash']), None
