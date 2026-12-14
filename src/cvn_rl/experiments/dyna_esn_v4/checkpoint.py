"""Streaming compressed atomic checkpoints; only active tasks retain replay."""
from __future__ import annotations

from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import shutil

from cvn_rl.experiments.dyna_esn_v1 import engine as base


def save(path, state, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload, temp = path.with_suffix('.payload.tmp'), path.with_suffix('.atomic.tmp')
    agent, replay = state['agent'], None
    if compact and not agent.is_dyna:
        replay = agent.policy.replay.data
        agent.policy.replay.data = deque(maxlen=agent.policy.replay.capacity)
    try:
        with gzip.open(payload, 'wb', compresslevel=1) as stream:
            pickle.dump(dict(state, resume_eligible=not compact), stream, protocol=5)
        header = dict(format='cvn_matched_v4_gzip_pickle', signature=state['signature'],
                      payload_sha256=base.sha(payload), resume_eligible=not compact)
        with temp.open('wb') as stream, payload.open('rb') as incoming:
            stream.write(json.dumps(header, sort_keys=True).encode() + b'\n')
            shutil.copyfileobj(incoming, stream, length=1024 * 1024)
        temp.replace(path)
    finally:
        if replay is not None:
            agent.policy.replay.data = replay
        payload.unlink(missing_ok=True)
        temp.unlink(missing_ok=True)


def load(path, signature, task, trace_hash=None, require_resume=False):
    path = Path(path)
    with path.open('rb') as stream:
        header = json.loads(stream.readline())
        if header['format'] != 'cvn_matched_v4_gzip_pickle' or header['signature'] != signature:
            raise ValueError('checkpoint format/source mismatch')
        digest = hashlib.sha256()
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != header['payload_sha256']:
            raise ValueError('checkpoint payload digest mismatch')
        if require_resume and not header['resume_eligible']:
            raise ValueError('compact final policy cannot resume replay-dependent training')
        stream.seek(0)
        stream.readline()
        with gzip.GzipFile(fileobj=stream, mode='rb') as compressed:
            state = pickle.load(compressed)  # Internally generated, digest-checked local artifact.
    if state['signature'] != signature or state['task'] != task:
        raise ValueError('checkpoint task/source mismatch')
    if trace_hash is not None and state['trace_hash'] != trace_hash:
        raise ValueError('checkpoint trace mismatch')
    if state['resume_eligible'] != header['resume_eligible']:
        raise ValueError('checkpoint resume eligibility mismatch')
    return state


class ByteCounter:
    def __init__(self):
        self.count = 0

    def write(self, value):
        self.count += len(value)
        return len(value)


def storage_upper_bound(agent, task_count=30):
    if agent.is_dyna:
        return dict(active_replay_uncompressed_upper_mib=0., final_policy_upper_mib=3.)
    p = agent.policy
    rows = list(p.replay.data)[:32]
    sink = ByteCounter()
    # One-at-a-time serialization deliberately overcounts per-item framing and
    # does not assume compression or a particular data entropy at full capacity.
    for item in rows:
        pickle.dump(item, sink, protocol=5)
    per_item = sink.count / max(len(rows), 1)
    replay = per_item * p.replay.capacity
    policy_bytes = sum(x.numel() * x.element_size() for x in p.q_net.parameters())
    policy_bytes *= 5  # online, target, Adam m/v, miscellaneous overhead
    if p.esn:
        policy_bytes += p.win.nbytes + p.wres.nbytes
    policy_bytes = max(policy_bytes * 2, 1024 * 1024)
    peak = 3 * (replay + policy_bytes) + task_count * policy_bytes + 32 * 2**20
    return dict(per_transition_serialized_upper_bytes=per_item,
        replay_capacity=p.replay.capacity, active_replay_uncompressed_upper_mib=replay / 2**20,
        final_policy_upper_mib=policy_bytes / 2**20, full_run_disk_upper_mib=peak / 2**20,
        scope='three active atomic gzip artifacts bounded by uncompressed size plus compact policies and 32MiB tables')
