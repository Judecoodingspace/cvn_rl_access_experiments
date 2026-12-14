import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cvn_rl.experiments.r5c2_v2.protocol import ROOT, array_hash, file_hash
from cvn_rl.reporting.r5c2_offline_data import load_trace


def function_bodies(path):
    result = {}
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.FunctionDef):
            for statement in ast.walk(node):
                if isinstance(statement, ast.ImportFrom) and any(a.name == 'load_trace' for a in statement.names):
                    statement.module = 'verified_offline_data_loader'
                    statement.level = 0
            result[node.name] = ast.dump(node, include_attributes=False)
    return result


def test_offline_statistics_and_plots_match_frozen_report():
    assert function_bodies(ROOT / 'src/cvn_rl/reporting/r5c2_training_diagnosis_offline.py') == function_bodies(
        ROOT / 'src/cvn_rl/experiments/r5c2_training_diagnostics/analysis.py')


def test_raw_loader_validates_file_and_array_identity(tmp_path):
    arrays = {'rate_mbps': np.arange(12.).reshape(3, 2, 2), 'power_cap': np.ones((3, 2, 2)),
              'position_m': np.ones((3, 2, 3))}
    path = tmp_path / 'physical.npz'
    np.savez_compressed(path, **arrays)
    meta = dict(schema='r5c2_physical_v2', physical_hash=array_hash(arrays), file_sha256=file_hash(path),
                slots=3, future_slots=0, seed=1, split='test', spec_hash='test')
    (tmp_path / 'manifest.json').write_text(json.dumps(meta), encoding='utf-8')
    item = {'path': str(tmp_path), 'physical_hash': meta['physical_hash']}
    bundle, trace = load_trace(item)
    assert trace is None and bundle.slots == 3
    for key in arrays:
        np.testing.assert_array_equal(bundle.arrays[key], arrays[key])
    with path.open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='identity'):
        load_trace(item)


def test_report_imports_and_math_work_when_torch_is_unavailable():
    source = """
import importlib.abc, json, sys
sys.path.insert(0, 'src')
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ImportError('torch intentionally unavailable')
sys.meta_path.insert(0, BlockTorch())
from cvn_rl.reporting.r5c2_training_diagnosis_offline import decomposition, interval
import numpy as np
matrix = np.arange(5)[:,None] + np.zeros((5,5))
assert decomposition(matrix)['fractions']['policy_seed'] == 1
assert len(interval(matrix, {'bootstrap_seed': 1, 'bootstrap_draws': 100}, True)) == 2
assert not any(n == 'torch' or n.startswith('torch.') for n in sys.modules)
print('Torch-free report imports and calculations passed')
"""
    run = subprocess.run([sys.executable, '-c', source], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
