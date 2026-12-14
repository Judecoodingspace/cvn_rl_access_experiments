import json
from types import SimpleNamespace
import pytest
import uuid
from cvn_rl.experiments.r5c5_v1 import protocol
from cvn_rl.experiments.r5c5_v1.runner import task
from test_r5c5_agent_adapter import entry


def setup(entry,tmp_path,monkeypatch):
    entry['execution_scope']='pilot'
    entry['storage']['result_mode']='full_debug'
    entry['pilot_budget']|=dict(rl_train_slots=40,warmup_slots=2,scored_slots=2,eval_episodes=1)
    root=protocol.ROOT/'tmp'/('r5c5_preflight_v1_test_'+uuid.uuid4().hex[:8])
    monkeypatch.setattr(protocol,'output_root',lambda _:root)
    value=dict(entry=entry,devices=dict(training='cpu',server='cpu'),protocol_hash='test',test_root=root)
    case=dict(condition_id='S00',num_vehicles=4,num_channels=1,regime='competitive',delivery='ideal',mac='priority_winner')
    dqi=SimpleNamespace(meta=dict(weights_sha256='dqi',preprocessing=dict(hash='pre',r_ref_mbps=10.)))
    occ=SimpleNamespace(meta=dict(weights_sha256='occupancy'))
    return value,case,dqi,occ


def test_completed_hash_resume_no_retraining_and_corrupt_reject(entry,tmp_path,monkeypatch):
    value,case,dqi,occ=setup(entry,tmp_path,monkeypatch)
    first=task(value,case,'ddqn_no_esn',dqi,occ)
    folder=value['test_root']/first['attempt']
    weights=(folder/'policy/policy.pt').read_bytes()
    resumed=task(value,case,'ddqn_no_esn',dqi,occ,resume=True)
    assert resumed['resumed'] and resumed['attempt']==first['attempt']
    assert (folder/'policy/policy.pt').read_bytes()==weights
    assert len(list((folder.parent).glob('attempt_*')))==1
    (folder/'train/ledger.sqlite').write_bytes(b'corrupt')
    with pytest.raises(ValueError):task(value,case,'ddqn_no_esn',dqi,occ,resume=True)


def test_interrupted_new_attempt_and_live_pid_rejected(entry,tmp_path,monkeypatch):
    value,case,dqi,occ=setup(entry,tmp_path,monkeypatch)
    parent=value['test_root']/'pilot_actors/S00_ddqn_no_esn_seed1';old=parent/'attempt_0001'
    old.mkdir(parents=True)
    (old/'task.json').write_text(json.dumps(dict(status='running',pid=1)),encoding='utf8')
    import psutil
    monkeypatch.setattr(psutil,'pid_exists',lambda _:True)
    with pytest.raises(ValueError):task(value,case,'ddqn_no_esn',dqi,occ,resume=True)
    monkeypatch.setattr(psutil,'pid_exists',lambda _:False)
    result=task(value,case,'ddqn_no_esn',dqi,occ,resume=True,with_eval=False)
    assert result['attempt'].endswith('attempt_0002')
    assert protocol.read_json(old/'task.json')['status']=='interrupted'
