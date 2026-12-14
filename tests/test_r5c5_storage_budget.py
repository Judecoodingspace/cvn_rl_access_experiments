from cvn_rl.experiments.r5c5_v1.storage_budget import episode_bound,formal_bound
from test_r5c5_mac_packets import entry


def test_full_scientific_matrix_is_retained(entry):
    bound=formal_bound(entry)
    assert bound['formal_episodes']==1070
    assert bound['formal_vt_slots']==219000000
    assert bound['numeric_payload_upper_bytes']<70*1024**3


def test_horizon_boundary_no_extra_reports():
    a=episode_bound(50,1000);b=episode_bound(50,4000)
    assert a['numeric_payload_upper_bytes']*4<b['numeric_payload_upper_bytes']
    assert a['terms']['decision_worker']==50*1000*72
    assert a['terms']['packet_samples']==50*1000*64
