"""Hand-calculated causality/FIFO/deadline cases; stubs are unit-only."""
import numpy as np
import pytest

from cvn_rl.experiments.r5c5_v1 import protocol
from cvn_rl.experiments.r5c5_v1.clock import Clock
from cvn_rl.experiments.r5c5_v1.messages import encode, decode
from cvn_rl.experiments.r5c5_v1.link import ControlLink
from cvn_rl.experiments.r5c5_v1.workers import Worker
from cvn_rl.experiments.r5c5_v1.guidance import GuidanceEngine


def entry():
    return protocol.read_json(protocol.ROOT / protocol.CONFIG)


def test_clock_phases_stability_causal_child_and_guard():
    clock, result = Clock(max_events_per_timestamp=20), []
    clock.at(10, "late_phase", lambda: result.append("history"), phase=3)
    def parent():
        result.append("parent")
        clock.at(10, "child", lambda: result.append("child"))
    clock.at(10, "parent", parent, phase=2)
    clock.run(10)
    assert result == ["parent", "child", "history"]
    child = next(r for r in clock.ledger if r["kind"] == "child")
    parent_record = next(r for r in clock.ledger if r["kind"] == "parent")
    assert child["parent_id"] == parent_record["event_id"]
    with pytest.raises(ValueError, match="backdated"):
        clock.at(9, "bad", lambda: None)
    looping = Clock(max_events_per_timestamp=5)
    def loop():
        looping.at(0, "loop", loop)
    looping.at(0, "loop", loop)
    with pytest.raises(ValueError, match="guard"):
        looping.run(0)


@pytest.mark.parametrize("m", [10,15,20,30,40,45])
def test_real_wire_lengths_roundtrip_and_header_overflow(m):
    fields = dict(snr=np.arange(m), rss=-np.arange(m), doppler=np.ones(m), valid=np.arange(m) % 2 == 0)
    wire = encode("telemetry", 1, 9000, 0, m, **fields)
    assert wire.bits == 96 + 96 * m + 8 * ((m + 7) // 8)
    decoded = decode(wire.data, m)
    for key, values in fields.items():
        np.testing.assert_array_equal(decoded[key], values.astype(bool if key == "valid" else np.float32))
    for kind, payload, expected in [("cam",dict(position=np.zeros(3)),192),
        ("theta",dict(theta=np.ones(m)),96+32*m), ("cap",dict(cap=np.ones(m)),96+32*m),
        ("dqi",dict(raw=np.ones(m),rho=np.zeros(m)),96+64*m)]:
        assert encode(kind,2,10000,65535,m,**payload).bits == expected
    with pytest.raises(ValueError, match="overflow"):
        encode("theta",1,2**32,65535,m,theta=np.zeros(m))
    with pytest.raises(ValueError, match="length"):
        decode(wire.data + b"x",m)


@pytest.mark.parametrize("stack", [0,100,500,1000,5000,10000])
def test_stack_does_not_occupy_fifo_and_zero_still_has_tx_propagation(stack):
    clock = Clock()
    settings = entry()["control_link"]
    arrived = []
    link = ControlLink(clock,settings,lambda _:np.array([[30.,0.,0.]]),[0.,0.,0.],stack_delay_us=stack)
    wire = encode("cam",1,0,0,10,position=np.zeros(3))
    first = link.enqueue(wire,("bs",),lambda w,vs,r:arrived.append(r["arrival_us"]))
    second = link.enqueue(wire,("bs",),lambda w,vs,r:arrived.append(r["arrival_us"]))
    clock.run(20000)
    assert (first["tx_start_us"],first["tx_end_us"],first["arrival_us"]) == (0,8,9+stack)
    assert (second["tx_start_us"],second["tx_end_us"],second["arrival_us"]) == (8,16,17+stack)
    assert arrived == [9+stack,17+stack]
    assert link.summary()["transmitted_bits"] == 384


def test_broadcast_uses_one_tx_farthest_geometry_at_service_start_and_censoring():
    clock=Clock()
    positions=np.array([[1.,0.,0.],[400.,0.,0.]])
    link=ControlLink(clock,entry()["control_link"],lambda _:positions,[0.,0.,0.],stack_delay_us=10000)
    msg=encode("theta",1,0,65535,10,theta=np.ones(10))
    row=link.enqueue(msg,(0,1),lambda *args:None)
    clock.run(100)
    assert row["distance_m"]==400 and row["propagation_us"]==2
    assert len(link.records)==1 and row["status"]=="transmitted"
    assert link.summary()["undelivered_messages"]==1


def test_arrival_order_can_differ_from_serial_tx_order():
    clock=Clock()
    positions=np.array([[3000.,0.,0.],[20.,0.,0.]])
    link=ControlLink(clock,entry()["control_link"],lambda _:positions,[0.,0.,0.])
    seen=[]
    for sender in (0,1):
        wire=encode("cam",1,0,sender,10,position=np.zeros(3))
        link.enqueue(wire,("bs",),lambda w,vs,r:seen.append(w.sender_id))
    clock.run(100)
    assert seen==[1,0]
    assert link.records[0]["tx_end_us"]==link.records[1]["tx_start_us"]==8


def test_worker_coalesce_retains_queue_position_and_snapshots_actual_start():
    clock=Clock()
    worker=Worker(clock,"server",coalesce=True)
    result=[]
    def submit(kind,duration,value):
        worker.submit(kind,lambda:(duration,value),lambda out,status:result.append(out))
    submit("a",100,"a")
    submit("b",10,"old_b")
    submit("c",10,"c")
    clock.at(20,"replace",lambda:submit("b",10,"latest_b"))
    clock.run(200)
    assert result==["a","latest_b","c"] and worker.coalesced==1
    assert [r["start_us"] for r in worker.jobs]==[0,100,110]
    assert worker.jobs[1]["release_us"]==20 and worker.jobs[1]["first_release_us"]==0


def test_vt_workers_independent_and_deadline_output_discard_keeps_cpu_busy():
    clock=Clock()
    a,b=Worker(clock,"vt0"),Worker(clock,"vt1")
    results=[]
    a.submit("decision",lambda:(1000,"late"),lambda out,status:results.append((out,status)),deadline_us=1000)
    a.submit("rx",lambda:(50,"a_rx"),lambda out,status:results.append((out,status)))
    b.submit("decision",lambda:(300,"ok"),lambda out,status:results.append((out,status)),deadline_us=1000)
    clock.run(500)
    assert results==[("ok","completed")] and a.active is not None
    clock.run(1100)
    assert results==[("ok","completed"),(None,"deadline_miss"),("a_rx","completed")]
    assert a.jobs[1]["start_us"]==1000


def test_predictor_start_barrier_waits_for_same_boundary_history():
    clock=Clock()
    state=[]
    worker=Worker(clock,"server",start_barrier=lambda kind:4)
    clock.at(1000,"release",lambda:worker.submit("dqi",lambda:(0,list(state)),lambda out,status:state.append(out)),phase=0)
    clock.at(1000,"history",lambda:state.append("boundary"),phase=3)
    clock.run(1000)
    assert state==["boundary",["boundary"]]


class UnitPredictor:
    def __init__(self):
        self.calls=[]
    def predict(self,window,**kwargs):
        self.calls.append((np.array(window,copy=True),kwargs))
        return np.full(window.shape[1],.5,np.float32)


def engine(stack=0,ideal=False):
    settings=entry()
    positions=np.array([[-50.,20.,1.5],[50.,20.,1.5]])
    pu=np.stack([np.linspace(-200,200,10),np.full(10,-30.),np.full(10,10.)],axis=-1)
    predictor=UnitPredictor()
    return GuidanceEngine(settings,positions,np.zeros_like(positions),pu,predictor,predictor,
        {"aggregation":80,"cap":80,"dqi":200,"occupancy":100,"rx":30},stack_delay_us=stack,ideal=ideal)


def frame(slot):
    return dict(position_m=np.array([[-50.,20.,1.5],[50.,20.,1.5]]),velocity_m_s=np.zeros((2,3)),
        occupancy=np.zeros(10,bool),snr_db=np.full((2,10),float(slot)),rss_dbm=np.full((2,10),-80.),
        doppler_hz=np.zeros((2,10)),report_mask=np.ones((2,10),bool))


def test_real_delayed_chain_changes_history_and_keeps_forecast_origin():
    fast,slow=engine(0),engine(10000)
    for t in range(240):
        fast.feed_completed(frame(t),t)
        slow.feed_completed(frame(t),t)
    assert fast.history.records[-1].aggregation.source_upper.max() > slow.history.records[-1].aggregation.source_upper.max()
    receipts=[r for r in slow.receipts if r["kind"]=="theta"]
    assert receipts and all(r["theta_target_expired"] for r in receipts)
    assert all(r["source_us"]%1000==0 and r["available_us"]>r["source_us"] for r in receipts)
    assert all(r["source_upper_us"]<r["origin_us"] for r in slow.snapshots if r["component"] in {"dqi","occupancy"})
    assert len(slow.clock.ledger)>0 and slow.link.summary()["undelivered_messages"]>0


def test_bs_occupancy_input_has_no_uplink_delay_and_ideal_matches_w1():
    a,b=engine(0,True),engine(10000,True)
    for t in range(220):
        a.feed_completed(frame(t),t)
        b.feed_completed(frame(t),t)
    ac=[w for w,kwargs in a.occupancy.calls if len(w)==50]
    bc=[w for w,kwargs in b.occupancy.calls if len(w)==50]
    assert len(ac)==len(bc) and all(np.array_equal(x,y) for x,y in zip(ac,bc))
    assert int(a.history.records[-1].aggregation.source_upper.max())==219
    assert a.vt_cache[0]["dqi"]["timestamp_us"]==220000


def test_rx_does_not_expose_payload_before_completion_and_rejects_old_sequence():
    e=engine()
    new=encode("theta",2,0,65535,10,theta=np.ones(10))
    e.arrive(new,(0,),dict(direction="DL",message_id=1,arrival_us=0))
    e.clock.run(29)
    assert "theta" not in e.vt_cache[0]
    e.clock.run(30)
    assert e.vt_cache[0]["theta"]["sequence"]==2
    old=encode("theta",1,0,65535,10,theta=np.zeros(10))
    e.arrive(old,(0,),dict(direction="DL",message_id=2,arrival_us=30))
    e.clock.run(60)
    assert e.vt_cache[0]["theta"]["sequence"]==2 and e.stale_rx==1
