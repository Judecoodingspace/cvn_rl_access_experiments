"""Contract binding, independent RNGs and output guards."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / 'revision_round2/review_comments/action_plans/r5c1_framework_comparison'
CONTRACT = DOC / 'design/experiment_contract_draft_v1_20261020.json'
PLAN = DOC / 'design/implementation_plan_v1_20261021.json'
ROWS = {'A1': (1, 'A'), 'A2': (2, 'A'), 'B1': (3, 'B'), 'B2': (4, 'B')}
PURPOSE = {'init': 11, 'explore': 12, 'replay': 13, 'har': 14, 'online': 15, 'evaluation': 16, 'capacity': 17}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inside(path, parent=ROOT):
    p = Path(path).resolve()
    if not p.is_relative_to(Path(parent).resolve()):
        raise ValueError('output escapes its declared root')
    return p


def write(path, value):
    p = inside(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_suffix(p.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, p)


def contract():
    c, p = read(CONTRACT), read(PLAN)
    if sha(CONTRACT) != p['contract_json_sha256'] or sha(ROOT/c['normative_companion']) != p['contract_markdown_sha256']:
        raise ValueError('contract drift from implementation plan')
    return c


def physical_entry():
    c = contract()
    rel = 'configs/r2_r05c02_dqi_sensitivity_v2.json'
    if sha(ROOT/rel) != c['locked_existing_sources'][rel]['sha256']:
        raise ValueError('physical parameter source drift')
    return read(ROOT/rel)


def seed(root, row, vehicle=10, purpose='init', evaluation=None):
    values = [int(root), ROWS[row][0]]
    if evaluation is not None:
        values.extend(map(int, evaluation))
    values.extend([int(vehicle), PURPOSE[purpose]])
    return int(np.random.SeedSequence(values).generate_state(1)[0])


def runtime():
    import torch
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@contextmanager
def initialized(seed_value):
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_value)
        yield


@contextmanager
def torch_stream(owner):
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(owner.torch_rng)
        try:
            yield
        finally:
            owner.torch_rng = torch.get_rng_state().clone()


def tree_hash(value):
    """Stable state hash, independent of pickle storage identifiers."""
    import torch
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            visit(x.detach().cpu().numpy())
        elif isinstance(x, torch.nn.Module):
            visit(type(x).__qualname__); visit(x.training); visit(x.state_dict())
            visit([(name,p.requires_grad) for name,p in x.named_parameters()])
        elif isinstance(x, torch.optim.Optimizer):
            visit(type(x).__qualname__); visit(x.state_dict())
        elif isinstance(x, np.ndarray):
            h.update(str((x.shape, x.dtype)).encode()); h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, dict):
            for key in sorted(x, key=repr):
                visit(key); visit(x[key])
        elif isinstance(x, (tuple, list)) or type(x).__name__ == 'deque':
            h.update(str(len(x)).encode())
            for item in x:
                visit(item)
        elif isinstance(x, np.random.Generator):
            visit(x.bit_generator.state)
        elif hasattr(x, '__dict__'):
            visit(vars(x))
        else:
            h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


def verify_config(path):
    v = read(path)
    if v.get('schema') != 'r5c1_framework_runtime_v1' or v.get('contract_sha256') != sha(CONTRACT):
        raise ValueError('config must bind the exact contract')
    expected = {'schema', 'contract_sha256', 'plan_sha256', 'formal_root', 'technical_root'}
    if set(v) != expected or v['plan_sha256'] != sha(PLAN):
        raise ValueError('unknown override or plan drift')
    c = contract()
    if v['formal_root'] != c['output']['planned_formal_root'] or v['technical_root'] != read(PLAN)['technical_preflight']['root']:
        raise ValueError('output root drift')
    return v


def tasks():
    return [{'row': row, 'repeat': r, 'root_seed': 65106100+r,
             'episodes': [65101000+100*r+e for e in range(1, 61)]}
            for r in range(1, 6) for row in ROWS]
