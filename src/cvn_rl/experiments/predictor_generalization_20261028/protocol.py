from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / 'configs/predictor_generalization_20261028.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def cfg():
    return read(CONFIG)


def output():
    return ROOT / cfg()['output_root']


def status(stage, **kw):
    write(output() / 'progress.json', dict(stage=stage, updated_unix=time.time(), pid=os.getpid(), **kw))
    print(json.dumps(dict(stage=stage, **kw)), flush=True)


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def protected_paths():
    c = cfg()
    paths = [ROOT/v for v in c['sources'].values()]
    paths += [(ROOT/c['sources'][k]).with_suffix('.meta.json') for k in ['dqi','occupancy']]
    old = ROOT / 'results/revision_round2/r5c4_predictor_ood_v2'
    paths += [old/'completion.json', old/'report_verification.json', old/'tables/predictor_shift_summary.csv']
    paths += list((ROOT/'src/cvn_rl/experiments/r5c4_ood_v2').glob('*.py'))
    paths += [ROOT/'src/cvn_rl/simulation/revision_physics.py', ROOT/'src/cvn_rl/simulation/dqi_labels.py',
              ROOT/'src/cvn_rl/predictors/attention_lstm.py', ROOT/'scripts/train_bs_occupancy_predictor.py']
    return paths


def snapshot():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in protected_paths()}


def verify_snapshot(value):
    for rel, h in value.items():
        if sha(ROOT/rel) != h:
            raise ValueError('protected input changed: ' + rel)


def own_sources():
    paths = list(Path(__file__).parent.glob('*.py')) + [CONFIG, ROOT/'scripts/predictor_generalization_20261028.py']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def require_frozen():
    frozen = read(output()/'study_frozen.json')
    if frozen['config_hash'] != sha(CONFIG) or frozen['sources'] != own_sources():
        raise ValueError('research source/config differs from sealed selection')
    verify_snapshot(frozen['protected'])
    for rel,h in frozen['checkpoint_files'].items():
        if sha(output()/rel) != h:
            raise ValueError('selected candidate/checkpoint changed: ' + rel)
    return frozen
