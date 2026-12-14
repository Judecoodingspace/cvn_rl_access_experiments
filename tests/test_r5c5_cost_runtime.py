import json
from pathlib import Path
import pytest
from cvn_rl.experiments.r5c5_v1 import protocol,cost_runtime as rt,cost_report


def test_namespace_rejects_old_results_and_arbitrary_paths():
    for value in ('results/e4_n10_pilot','tmp/r5c5_preflight_v1_w5_20261014','tmp/../results/x'):
        with pytest.raises(ValueError):rt.root_path(value)


def test_space_stops_before_next_episode_for_both_limits(tmp_path):
    plan={'freeze':{'config':{'new_output_cap_bytes':1000}}}
    assert rt.check_space(tmp_path,plan,100,free=10**9,used=0)['next_episode_planning_bytes']==100
    with pytest.raises(ValueError,match='cap'):rt.check_space(tmp_path,plan,200,free=10**9,used=900)
    with pytest.raises(ValueError,match='free space'):rt.check_space(tmp_path,plan,100,free=10,used=0)


def test_live_controller_lock_cannot_be_taken_twice(tmp_path):
    with rt.controller_lock(tmp_path):
        with pytest.raises(ValueError,match='active'):
            with rt.controller_lock(tmp_path):pass
    assert not (tmp_path/'controller.lock').exists()


def test_stale_controller_lock_can_be_recovered(tmp_path):
    (tmp_path/'controller.lock').write_text(json.dumps({'pid':99999999,'process_created':0}))
    with rt.controller_lock(tmp_path):assert (tmp_path/'controller.lock').exists()
    assert not (tmp_path/'controller.lock').exists()


def test_completed_task_verifies_content_and_task_identity(tmp_path):
    task={'task_id':'sample','slots':320};parent=tmp_path/'episodes'/'sample';folder=parent/'attempt_0001';folder.mkdir(parents=True)
    (folder/'result.json').write_text('{"a":1}')
    (folder/'task_manifest.json').write_text(json.dumps({'files':rt.manifest(folder)}))
    (parent/'completed.json').write_text(json.dumps({'task_hash':protocol.digest(task),'attempt':folder.name,'manifest_sha256':protocol.file_hash(folder/'task_manifest.json')}))
    assert rt.completed(tmp_path,task)==folder
    with pytest.raises(ValueError,match='specification'):rt.completed(tmp_path,task|{'slots':2000})
    (folder/'result.json').write_text('{"a":2}')
    with pytest.raises(ValueError,match='artifact'):rt.completed(tmp_path,task)


def test_gate_rejects_wrong_freeze_and_changed_evidence(tmp_path,monkeypatch):
    monkeypatch.setattr(rt,'root_path',lambda p:Path(p))
    (tmp_path/'evidence').write_text('ok')
    (tmp_path/'cost_preflight.json').write_text(json.dumps({'preflight_passed':True,'freeze_hash':'one','evidence_files':{'evidence':protocol.file_hash(tmp_path/'evidence')}}))
    rt.verify_gate(tmp_path,'one')
    with pytest.raises(ValueError,match='stale'):rt.verify_gate(tmp_path,'two')
    (tmp_path/'evidence').write_text('changed')
    with pytest.raises(ValueError,match='artifact'):rt.verify_gate(tmp_path,'one')


def test_signaling_counts_partial_tx_once_and_excludes_future(tmp_path):
    import numpy as np
    (tmp_path/'metrics').mkdir()
    cols=['message_id','enqueue_us','tx_start_us','tx_end_us','arrival_us','bits','tx_wait_us','tx_duration_us','propagation_us','stack_delay_us','received']
    # 1ms horizon, 1Mbit/s. First message 500 bits complete; second has 300/1000 bits serialized; third still queued.
    a=np.array([[1,0,0,500,501,500,0,500,1,0,1],[2,0,700,1700,1701,1000,700,1000,1,0,0],[3,1,-1,-1,-1,100,0,0,0,0,0]],dtype='<i8')
    a.tofile(tmp_path/'metrics/control_telemetry.i64')
    (tmp_path/'metrics_manifest.json').write_text(json.dumps({'numeric_tables':{'control_telemetry':{'path':'metrics/control_telemetry.i64','columns':cols}}}))
    out=cost_report.signaling(tmp_path,{'guidance':{'control_link':{'queued_bits_at_end':100}}},{'value':{'entry':{'control_link':{'rate_bps':1000000}}}},1)
    assert out['ul_offered_bits']==1600 and out['ul_serialized_bits']==800
    assert out['ul_completed_message_bits']==500 and out['tx_outstanding_bits']==800
    assert out['dl_serialized_bits']==0


def test_failed_worker_preserves_attempt_and_resume_makes_new_one(tmp_path,monkeypatch):
    # Controller recovery is checked without a second real physical episode.
    import cvn_rl.experiments.r5c5_v1.hardware as hw
    monkeypatch.setattr(rt,'root_path',lambda p:Path(p))
    task={'task_id':'one','slots':320,'profile_id':'P00'}
    plan={'mode':'preflight','tasks':[task],'profiles':{'P00':{'num_vehicles':10}},'freeze':{'files':{},'hardware_identity':{},'freeze_hash':'f','config':{'new_output_cap_bytes':2*1024**3}},'plan_hash':'p'}
    monkeypatch.setattr(rt,'read_plan',lambda root:plan)
    monkeypatch.setattr(hw,'observe',lambda root:{})
    monkeypatch.setattr(hw,'identity',lambda x:x)
    monkeypatch.setattr(rt,'check_space',lambda *a,**kw:{})
    class Failed:
        pid=__import__('os').getpid();returncode=7
        def poll(self):return 7
    monkeypatch.setattr(rt.subprocess,'Popen',lambda *a,**kw:Failed())
    for resume in (False,True):
        with pytest.raises(ValueError,match='episode failed'):rt.run(tmp_path,resume=resume)
    parent=tmp_path/'episodes/one'
    assert len(list(parent.glob('attempt_*/task.json')))==2
    assert all(json.loads(p.read_text())['status']=='failed' for p in parent.glob('attempt_*/task.json'))
    assert not (parent/'completed.json').exists()


def test_resume_skips_verified_completed_work(tmp_path,monkeypatch):
    import cvn_rl.experiments.r5c5_v1.hardware as hw
    monkeypatch.setattr(rt,'root_path',lambda p:Path(p))
    plan={'mode':'preflight','tasks':[{'task_id':'done'}],'freeze':{'files':{},'hardware_identity':{},'freeze_hash':'f'}}
    monkeypatch.setattr(rt,'read_plan',lambda root:plan);monkeypatch.setattr(hw,'observe',lambda root:{})
    monkeypatch.setattr(hw,'identity',lambda x:x);monkeypatch.setattr(rt,'completed',lambda *a:tmp_path)
    monkeypatch.setattr(rt.subprocess,'Popen',lambda *a,**kw:pytest.fail('completed task restarted'))
    rt.run(tmp_path,resume=True)
