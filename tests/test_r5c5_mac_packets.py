import json
from pathlib import Path
import numpy as np
import pytest

from cvn_rl.experiments.r5c5_v1.packets import Packets
from cvn_rl.experiments.r5c5_v1.mac import MAC
from cvn_rl.experiments.r5c5_v1.guidance import GuidanceEngine
from cvn_rl.experiments.r5c5_v1.environment import Environment,DiagnosticSelector
from cvn_rl.experiments.r5c5_v1.state import build_state
from cvn_rl.experiments.r5c5_v1.schema import feature_slices

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def entry():
    return json.loads((ROOT/"configs/r2_r05c05_scalability_v1.json").read_text(encoding="utf8"))


class ZeroDraw:
    def integers(self,cw):
        return 0


def request(v,packet,decision=1,now=0,channel=0):
    return dict(vt=v,packet_id=packet["packet_id"],decision_id=decision,release_us=now,
                start_us=now,complete_us=now,channel=channel)


def test_fifth_failure_partial_bits_survive_and_zero_wait(entry):
    p=Packets(2,size_bits=100,capacity=10)
    for v in range(2):p.arrive(v,0)
    p.serve(0,1.,0,25,grant_id=1,channel=0)
    mac=MAC(p,"slotted_random_backoff",entry["mac"],3);mac.rng=ZeroDraw()
    for slot in range(5):
        mac.begin_slot(slot,1)
        requests=[request(v,p.hol(v),slot*2+v,slot*1000) for v in range(2)]
        for r in requests:mac.submit(r)
        assert mac.arbitrate(requests,slot*1000,np.zeros((2,1)))==[]
        mac.end_slot()
    assert [r["cw"] for r in mac.attempts[::2][:-1]]==[4,8,16,32]
    assert len(mac.cycles)==2 and all(r["attempts"]==5 for r in mac.cycles)
    assert p.records[0]["served_bits"]==25 and p.records[0]["discarded_bits"]==75
    assert p.records[0]["mac_attempts"]==5
    assert p.summary(0,5000)["bit_conservation_passed"]


def test_backoff_two_skips_two_whole_subsequent_slots(entry):
    class TwoDraw:
        def integers(self,cw):return 2
    p=Packets(2)
    for v in range(2):p.arrive(v,0)
    mac=MAC(p,"slotted_random_backoff",entry["mac"],4);mac.rng=TwoDraw()
    mac.begin_slot(0,1)
    rs=[request(v,p.hol(v)) for v in range(2)]
    for r in rs:mac.submit(r)
    mac.arbitrate(rs,0,np.zeros((2,1)));mac.end_slot()
    assert list(mac.wait)==[2,2]
    for slot,remaining in ((1,1),(2,0)):
        mac.begin_slot(slot,1)
        with pytest.raises(ValueError):mac.submit(request(0,p.hol(0)))
        mac.end_slot();assert mac.wait[0]==remaining
    mac.begin_slot(3,1);mac.submit(request(0,p.hol(0)))


def test_grant_closes_cycle_and_packet_can_have_more_than_five_attempts(entry):
    p=Packets(1,size_bits=100)
    p.arrive(0,0);mac=MAC(p,"slotted_random_backoff",entry["mac"],5)
    for slot in range(6):
        mac.begin_slot(slot,1);r=request(0,p.hol(0),slot,slot*1000)
        mac.submit(r);assert mac.arbitrate([r],slot*1000,np.zeros((1,1)))==[r]
        p.serve(0,1.,slot*1000,slot*1000+1,grant_id=slot,channel=0);mac.end_slot()
        assert mac.active[0] is None
    assert len(mac.cycles)==6 and p.hol(0)["mac_attempts"]==6


def test_priority_loser_has_no_retry_budget_or_backoff(entry):
    p=Packets(2)
    for v in range(2):p.arrive(v,0)
    mac=MAC(p,"priority_winner",entry["mac"],6)
    for slot in range(7):
        mac.begin_slot(slot,1);rs=[request(v,p.hol(v),slot*2+v,slot*1000) for v in range(2)]
        for r in rs:mac.submit(r)
        assert mac.arbitrate(rs,slot*1000,np.array([[1.],[0.]]))==[rs[0]]
        mac.end_slot()
    assert mac.active[1]["attempts"]==7 and mac.active[1]["failures"]==0
    assert not mac.wait.any() and p.hol(1)["status"]=="pending"


def test_packet_cohort_overflow_multi_piece_carry_and_censor():
    p=Packets(1,size_bits=100,capacity=2)
    a=p.arrive(0,0);b=p.arrive(0,1000);c=p.arrive(0,1000)
    assert c["drop_reason"]=="overflow"
    assert p.serve(0,1.,1000,1150,grant_id=1,channel=0)==150
    assert a["completion_us"]==1100 and b["first_tx_us"]==1100
    assert b["remaining_bits"]==50 and b["mac_attempts"]==0
    s=p.summary(1000,2000)
    assert s["cohort_packets"]==2 and s["cohort_dropped"]==1 and s["cohort_right_censored"]==1
    assert s["window_served_bits"]==150 and s["cohort_completed"]==0
    assert s["generated_bits"]==s["served_bits"]+s["discarded_bits"]+s["remaining_bits"]
    assert p.summary(3000,4000)["cohort_plr"] is None


def row(n=1,m=1,*,busy=False,arrival=True,rate=1.):
    return dict(position_m=np.tile([100.,20.,1.5],(n,1)),velocity_m_s=np.zeros((n,3)),
        occupancy=np.full(m,busy),snr_db=np.zeros((n,m)),rss_dbm=np.zeros((n,m)),
        doppler_hz=np.zeros((n,m)),report_mask=np.ones((n,m),bool),sensing_idle=np.ones((n,m)),
        arrivals=np.full(n,arrival),contention_priority=np.arange(n)[:,None]*np.ones((n,m)),
        gain_bs_true=np.ones((n,m)),gain_pu_true=np.ones((n,m))*1e-15,
        noise_mw=np.ones(m),pu_to_vt_interference_mw=np.ones((n,m)),
        pu_tolerance_mw=np.ones(m)*1e-10,bandwidth_mhz=np.ones(m),rate_mbps=np.full((n,m),rate))


def environment(entry,n=1,m=1,*,duration=300,ideal=False,mode="priority_winner",selector=None):
    r=row(n,m)
    g=GuidanceEngine(entry,r["position_m"],r["velocity_m_s"],np.tile([0.,-30.,10.],(m,1)),None,None,
        dict(aggregation=80,cap=100,dqi=300,occupancy=150,rx=30),ideal=ideal)
    return Environment(g,selector or DiagnosticSelector(),duration,mac_mode=mode,seed=77,r_ref=10.)


def test_300us_decision_leaves_700us_service(entry):
    e=environment(entry);e.step(row(),0);e.finish()
    assert e.grants[0]["start_us"]==300 and e.grants[0]["served_bits"]==700
    assert e.mac.cycles[0]["first_grant_us"]-e.mac.cycles[0]["first_release_us"]==300
    assert e.decisions[0]["state"][feature_slices(1)["current_cqi"]][0]==0


@pytest.mark.parametrize("duration",[1000,1200])
def test_deadline_reject_preserves_action_keeps_cpu_and_packet(entry,duration):
    e=environment(entry,duration=duration)
    e.step(row(),0);e.step(row(arrival=False),1);e.finish()
    assert e.decisions[0]["status"]=="deadline_miss" and e.decisions[0]["requested_action"]==1
    assert not e.grants and not e.mac.attempts and e.packets.hol(0)["status"]=="pending"
    if duration==1200:
        assert e.slots[1]["forced_reasons"][0]=="cpu_busy"
        assert len(e.decisions)==1
    assert e.g.vt[0].jobs[0]["finish_us"]==duration


def test_independent_workers_latest_eligible_finish_gate(entry):
    e=environment(entry,n=2,m=2)
    # VT0 occupied across release; VT1 remains independently eligible.
    e.clock.at(0,"busy",lambda:e.g.vt[0].submit("rx_probe",lambda:(1100,None),lambda *_:None),phase=0)
    e.step(row(2,2),0);e.finish()
    assert len(e.decisions)==1 and e.decisions[0]["vt"]==1
    assert e.slots[0]["gate_us"]==300 and all(g["vt"]==1 for g in e.grants)


def test_mid_decision_rx_is_fifo_tail_and_snapshot_immutable(entry):
    e=environment(entry)
    committed=[]
    e.clock.at(50,"rx_incoming",lambda:e.g.vt[0].submit("rx_probe",lambda:(100,None),
        lambda *_:committed.append(e.clock.now_us)))
    e.step(row(),0);e.finish()
    assert committed==[400] and e.grants[0]["start_us"]==300
    jobs=e.g.vt[0].jobs
    assert jobs[0]["component"]=="decision" and jobs[1]["component"]=="rx_probe"
    assert jobs[1]["start_us"]>=300


def test_cap_gate_cancellation_is_not_mac_failure(entry):
    class Underlay:
        name="test_underlay"
        def select(self,state,mask,**kwargs):return 2
    e=environment(entry,selector=Underlay())
    e.g.vt_cache[0]["cap"]=dict(available_us=0,timestamp_us=0,sequence=100,cap=np.ones(1))
    def lower():
        e.g.vt_cache[0]["cap"]=dict(available_us=300,timestamp_us=300,sequence=101,cap=np.array([.1]))
    e.clock.at(300,"cap_before_gate",lower,phase=0)
    e.step(row(),0);e.finish()
    assert e.decisions[0]["cancel_reason"]=="cap_changed"
    assert e.decisions[0]["requested_action"]==2 and e.decisions[0]["effective_action"]==0
    assert not e.mac.attempts and e.packets.hol(0)["status"]=="pending"


def test_overlay_busy_is_access_violation_zero_goodput(entry):
    e=environment(entry);e.step(row(busy=True),0);e.finish()
    assert e.grants[0]["rate_mbps"]==0 and e.grants[0]["pu_access_violation"]
    assert e.packets.hol(0)["first_tx_us"] is None


def test_underlay_uses_actual_gain_noise_interference_and_frozen_power(entry):
    class Underlay:
        name="test_underlay"
        def select(self,state,mask,**kwargs):return 2
    e=environment(entry,selector=Underlay())
    e.g.vt_cache[0]["cap"]=dict(available_us=0,timestamp_us=0,sequence=100,cap=np.array([.5]))
    r=row(busy=True);r["gain_pu_true"][0,0]=1.
    e.step(r,0);e.finish();g=e.grants[0]
    assert g["rate_mbps"]==pytest.approx(np.log2(1+.5/(1+1)))
    assert g["served_bits"]==pytest.approx(700*g["rate_mbps"])
    assert g["pu_interference_violation"]


def test_ideal_closure_and_one_grant_per_channel(entry):
    e=environment(entry,n=2,ideal=True)
    e.step(row(2),0);e.finish()
    assert e.slots[0]["gate_us"]==0 and len(e.grants)==1
    assert e.grants[0]["served_bits"]==1000
    assert all(d["complete_us"]==0 for d in e.decisions)


def test_slotted_collision_and_boundary_previous_feedback(entry):
    e=environment(entry,n=2,ideal=True,mode="slotted_random_backoff")
    e.mac.rng=ZeroDraw()
    e.step(row(2),0);e.step(row(2,arrival=False,rate=5.),1);e.finish()
    assert not e.grants and len(e.mac.attempts)==4
    for d in e.decisions[2:]:
        fields=feature_slices(1)
        assert d["state"][fields["previous_channel_load"]]==[1.]
        assert d["state"][fields["last_mac_result"]]==[-1.]
        assert d["state"][fields["current_cqi"]]==pytest.approx([.1])


def test_state_width_source_age_no_future_or_global_counts(entry):
    cache=dict(dqi=dict(raw=np.ones(30),rho=np.zeros(30),timestamp_us=0,available_us=500,sequence=1))
    kwargs=dict(vt=0,vehicles=30,sensing=np.ones(30),previous_rate=np.ones(30),r_ref=10.,cache=cache,
        hol=None,queue_length=0,last_channel=-1,previous_proxy=np.zeros(30),last_result=0,cycle=None,backoff=0)
    s,mask=build_state(entry,now_us=101000,**kwargs)
    assert s.shape==(255,) and mask.shape==(61,) and mask.sum()==1
    assert np.all(s[feature_slices(30)["fresh_dqi"]]==0)
    assert not s.flags.writeable and not mask.flags.writeable
    with pytest.raises(ValueError):build_state(entry,now_us=0,**kwargs)


def test_timeout_unknown_not_pass_and_drops_remain_failure(entry):
    p=Packets(1);p.arrive(0,0);mac=MAC(p,"priority_winner",entry["mac"],8)
    mac.begin_slot(0,1);mac.submit(request(0,p.hol(0)))
    assert mac.summary(0,9000)["timeout_unknown"]==1
    assert mac.summary(0,9000)["timeout_rate"] is None
    assert mac.summary(0,10000)["timeout_count"]==1


def test_tiny_pieces_have_nonzero_window_bits_despite_equal_rounded_times():
    p=Packets(1,size_bits=1,capacity=3)
    for _ in range(3):p.arrive(0,0)
    p.serve(0,10.,0,1,grant_id=1,channel=0)
    assert p.summary(0,1000)["window_served_bits"]==3
    assert p.records[1]["completion_us"]==1


def test_mac_scored_window_excludes_warmup_attempts(entry):
    p=Packets(1);p.arrive(0,0);mac=MAC(p,"priority_winner",entry["mac"],1)
    mac.begin_slot(0,1);r=request(0,p.hol(0));mac.submit(r)
    mac.arbitrate([r],0,np.ones((1,1)))
    summary=mac.summary(1000,2000)
    assert summary["total_attempts"]==1 and summary["attempts"]==0
    assert summary["contention_loss"] is None


def test_finish_commits_last_completed_history_without_next_slot_ticks(entry):
    e=environment(entry,ideal=True)
    for t in range(10):e.step(row(arrival=False),t)
    e.finish()
    assert e.g.last_source_slot==9 and len(e.g.history.records)==10
    assert not any(r["kind"]=="guidance_ticks" and r["time_us"]==10000 for r in e.clock.ledger)
    assert e.slots[-1]["settled"]
    e.finish()
    with pytest.raises(ValueError):e.step(row(),10)


def test_no_access_reasons_separate_empty_illegal_and_autonomous(entry):
    e=environment(entry,ideal=True);e.step(row(arrival=False),0);e.finish()
    assert e.slots[0]["forced_reasons"]==["queue_empty"]
    e=environment(entry);r=row();r["sensing_idle"][:]=0
    e.step(r,0);e.finish()
    assert e.slots[0]["forced_reasons"]==["no_legal_action"]
    class Abstain:
        name="test_abstain"
        def select(self,state,mask,**kwargs):return 0
    e=environment(entry,selector=Abstain());e.step(row(),0);e.finish()
    assert e.slots[0]["forced_reasons"]==["autonomous_no_access"]
