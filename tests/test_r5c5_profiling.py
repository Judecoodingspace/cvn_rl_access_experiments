import numpy as np
import pytest
from test_r5c5_agent_adapter import entry
from cvn_rl.experiments.r5c5_v1.agent_adapter import AgentAdapter
from cvn_rl.experiments.r5c5_v1.local_actor import FrozenLocalActor
from cvn_rl.experiments.r5c5_v1.profiling import statistics,calibrate
from cvn_rl.experiments.r5c5_v1 import workloads,protocol
from cvn_rl.experiments.r5c5_v1.history import ReportCache
from cvn_rl.experiments.r5c5_v1.messages import encode,decode


@pytest.mark.parametrize('name',protocol.AGENTS)
def test_frozen_deployment_matches_trained_adapter_without_optimizer_replay(entry,tmp_path,name):
    trained=AgentAdapter(entry,name,2,1,23,training_device='cpu',eval_mode=True)
    trained.save(tmp_path/'policy',dependencies={'sealed':'models'},root=tmp_path)
    frozen=FrozenLocalActor(entry,tmp_path/'policy',2,1,name,{'sealed':'models'})
    assert not hasattr(frozen.core,'optimizer') and not hasattr(frozen.core,'replay')
    rng=np.random.default_rng(31)
    for slot in range(10):
        trained.current_slot=slot;trained.frames=[dict(ready=True,decision_id=None) for _ in range(2)]
        for vt in range(2):
            state=rng.random(23).astype(np.float32);mask=np.array([True,True,slot%2==0])
            a=trained.select(state,mask,vt=vt,slot=slot,decision_id=slot*2+vt+1)
            b=frozen.select(state,mask,vt=vt,slot=slot,decision_id=slot*2+vt+1)
            assert a==b
        if frozen.esn: np.testing.assert_array_equal(trained.core.reservoir_states,frozen.states)
    with pytest.raises(ValueError):FrozenLocalActor(entry,tmp_path/'policy',2,1,name,{'other':'models'})


def test_full_aggregation_is_quarantined_and_receive_ready_time():
    cache=ReportCache(2,[5.],100.)
    wires=[encode('telemetry',1,9000,v,1,snr=np.array([v+5.]),rss=np.array([-80.]),
        doppler=np.array([10.]),valid=np.ones(1,bool)) for v in range(2)]
    staged,agg=workloads.aggregation(cache,wires,10500)
    assert cache.revision==0 and not cache.valid.any()
    assert staged.revision==2 and agg.snapshot_us==10500
    np.testing.assert_allclose(agg.features[:,0],[5.1])
    cap=encode('cap',3,10500,65535,1,cap=np.ones(1))
    prepared=workloads.receive(cap,1,None,10600)
    assert prepared['available_us']==10600 and not prepared['cap'].flags.writeable
    assert workloads.receive(cap,1,prepared,10700) is None


def test_budget_uses_full_round_tail_max_not_sum_or_batch_division():
    stats=statistics([[1.]*1000,[2.]*1000,[3.]*1000])
    assert stats['samples']==3000 and stats['budget_us']==3
    server={k:{'budget_us':v} for k,v in [('cap_messages_0',8),('cap_messages_10',11),
        ('aggregation_messages_0',20),('aggregation_messages_20',30),('dqi_full_B1',100),('occupancy_full_BM',70)]}
    local={k:{'budget_us':v} for k,v in [('local_full_ready',80),('local_full_backoff',90),
        ('batchN_full_throughput_only',10000),('q_forward_B1_diagnostic',15),
        ('rx_cap_full',10),('rx_dqi_full',12),('rx_theta_full',14)]}
    result=calibrate(dict(num_vehicles=10),dict(server={'workloads':server},**{n:{'workloads':local} for n in protocol.AGENTS}))
    assert result['local_us']['proposed_esn_ddqn']==90
    assert result['server_us']['aggregation']==30 and result['server_us']['dqi']==100
