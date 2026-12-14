"""W4 causal slot adapter. Actor is supplied by W5; no optimizer runs here."""
import numpy as np
from .clock import microseconds
from .packets import Packets
from .mac import MAC
from .state import build_state
from .schema import state_spec


class DiagnosticSelector:
    """Deterministic channel rotation for mechanism checks, NOT an RL backbone."""
    name="diagnostic_channel_rotation"

    def select(self, state, mask, *, vt, slot, decision_id):
        m=(len(mask)-1)//2
        for offset in range(m):
            channel=(vt+slot+offset)%m
            for index in (1+2*channel,2+2*channel):
                if mask[index]:
                    return index
        return 0


class Environment:
    def __init__(self, guidance, selector, decision_us, *, mac_mode, seed, r_ref):
        microseconds(decision_us)
        self.g=guidance;self.entry=guidance.entry;self.clock=guidance.clock
        self.n,self.m=guidance.n,guidance.m
        self.selector,self.decision_us,self.r_ref=selector,decision_us,r_ref
        self.packets=Packets(self.n,self.entry["packets"]["size_bits"],self.entry["packets"]["queue_capacity"])
        self.mac=MAC(self.packets,mac_mode,self.entry["mac"],seed)
        self.previous_rate=np.zeros((self.n,self.m))
        self.previous_proxy=np.zeros_like(self.previous_rate)
        self.previous_result=np.zeros(self.n,int)
        self.decisions,self.grants,self.slots=[],[],[]
        self.last_slot=-1
        self.current=None
        self.finished=False
        self.retain_decision_vectors=True

    def _snapshot(self, v, row):
        return build_state(self.entry,now_us=self.clock.now_us,vt=v,vehicles=self.n,
            sensing=row["sensing_idle"][v],previous_rate=self.previous_rate[v],r_ref=self.r_ref,
            cache=self.g.vt_cache[v],hol=self.packets.hol(v),queue_length=len(self.packets.queues[v]),
            last_channel=int(self.mac.last_channel[v]),previous_proxy=self.previous_proxy[v],
            last_result=self.previous_result[v],cycle=self.mac.active[v],backoff=int(self.mac.wait[v]))

    def step(self, row, slot):
        if self.finished or slot!=self.last_slot+1:
            raise ValueError("consecutive online slots required")
        start,end=slot*1000,(slot+1)*1000
        frozen={k:np.array(v,copy=True) for k,v in row.items()}
        outcome=dict(slot=slot,start_us=start,end_us=end,gate_us=None,
            settled=False,
            served_bits=[0.]*self.n,drops=[0]*self.n,contention=[0]*self.n,
            violation=[False]*self.n,requested_actions=[0]*self.n,effective_actions=[0]*self.n,
            decision_ids=[None]*self.n,forced_reasons=[None]*self.n,
            cancel_reasons=[None]*self.n,
            busy_channels=int(np.sum(frozen["occupancy"])),pu_violating_channels=0,transmissions=0)
        self.slots.append(outcome)
        before=self.packets.drop_counts.copy()
        candidates=[];projected=[]
        def local_world():
            self.mac.begin_slot(slot,self.m)
            for v in range(self.n):
                if frozen["arrivals"][v]:
                    self.packets.arrive(v,start)
        def release_round():
            if hasattr(self.selector,'begin_slot'):
                self.selector.begin_slot(self,frozen,slot)
            for v in range(self.n):
                worker=self.g.vt[v]
                if worker.active is not None or worker.pending:
                    outcome["forced_reasons"][v]="cpu_busy"
                    self.clock.note("decision_not_released",vt=v,slot=slot,reason="cpu_busy")
                    continue
                decision=dict(decision_id=len(self.decisions)+1,vt=v,slot=slot,release_us=start,
                    start_us=None,complete_us=None,packet_id=None,cycle_id=None,
                    requested_action=None,effective_action=0,status="running",cancel_reason=None)
                self.decisions.append(decision);outcome["decision_ids"][v]=decision["decision_id"]
                def begin(v=v,decision=decision):
                    state,mask=self._snapshot(v,frozen)
                    action=self.selector.select(state,mask,vt=v,slot=slot,decision_id=decision["decision_id"])
                    if type(action) is not int or not 0<=action<len(mask) or not mask[action]:
                        raise ValueError("actor returned invalid/masked action")
                    hol=self.packets.hol(v)
                    decision.update(start_us=self.clock.now_us,requested_action=action,
                        packet_id=hol["packet_id"] if hol else None,
                        legal_action_count=int(np.sum(mask)),
                        snapshot_cache_sequences={k:r["sequence"] for k,r in self.g.vt_cache[v].items()})
                    if self.retain_decision_vectors:
                        decision.update(state=state.tolist(),mask=mask.tolist())
                    outcome["requested_actions"][v]=action
                    duration=0 if self.g.ideal else self.decision_us
                    decision["projected_finish_us"]=self.clock.now_us+duration
                    if decision["projected_finish_us"]<end:
                        projected.append(decision["projected_finish_us"])
                    if action:
                        channel=(action-1)//2
                        mode="overlay" if action%2 else "underlay"
                        cap=self.g.vt_cache[v].get("cap")
                        power=self.entry["physics"]["p_max_mw"] if mode=="overlay" else min(
                            self.entry["physics"]["p_max_mw"],float(cap["cap"][channel]))
                        decision.update(channel=channel,mode=mode,power_mw=power)
                    return duration,action
                def complete(result,status,v=v,decision=decision):
                    decision["complete_us"]=self.clock.now_us
                    if status=="deadline_miss":
                        decision.update(status="deadline_miss",cancel_reason="cpu_deadline")
                        outcome["forced_reasons"][v]="cpu_deadline"
                        outcome['cancel_reasons'][v]='cpu_deadline'
                    elif result==0:
                        decision["status"]="no_access"
                        outcome["forced_reasons"][v]=("backoff" if v in self.mac.skipped else
                            "queue_empty" if decision["packet_id"] is None else
                            "no_legal_action" if decision["legal_action_count"]==1 else "autonomous_no_access")
                    elif self.packets.hol(v) is None or self.packets.hol(v)["packet_id"]!=decision["packet_id"]:
                        decision.update(status="cancelled",cancel_reason="hol_changed")
                        outcome['cancel_reasons'][v]='hol_changed'
                    else:
                        self.mac.submit(decision)
                        decision["status"]="submitted"
                        candidates.append(decision)
                worker.submit("decision",begin,complete,deadline_us=end,metadata={"decision_id":decision["decision_id"],"slot":slot})
                if decision["projected_finish_us"]>=end:
                    def expire(decision=decision,v=v):
                        decision.update(status="deadline_miss",cancel_reason="cpu_deadline")
                        outcome["forced_reasons"][v]="cpu_deadline"
                        outcome['cancel_reasons'][v]='cpu_deadline'
                    self.clock.at(end,"decision_deadline",expire,phase=0,metadata={"decision_id":decision["decision_id"]})
            gate=max(projected,default=start)
            outcome["gate_us"]=gate
            self.clock.at(gate,"mac_gate",arbitrate,phase=6,metadata={"slot":slot})
        def arbitrate():
            legal=[]
            for d in candidates:
                v=d["vt"];hol=self.packets.hol(v)
                reason=None
                if hol is None or hol["packet_id"]!=d["packet_id"]:
                    reason="hol_changed"
                elif d["mode"]=="underlay":
                    cap=self.g.vt_cache[v].get("cap")
                    latest=float(cap["cap"][d["channel"]]) if cap else 0.
                    if (latest/self.entry["physics"]["p_max_mw"]<=self.entry["mask"]["normalized_cap_min"]
                            or d["power_mw"]>latest):
                        reason="cap_changed"
                if reason:
                    d.update(status="cancelled",cancel_reason=reason)
                    outcome['cancel_reasons'][v]=reason
                else:
                    legal.append(d);outcome["effective_actions"][v]=d["requested_action"]
                    d["effective_action"]=d["requested_action"]
            winners=self.mac.arbitrate(legal,self.clock.now_us,frozen["contention_priority"])
            for d in legal:
                d["status"]="grant" if d in winners else "mac_failure"
                outcome["contention"][d["vt"]]=int(d not in winners)
            for d in winners:
                v,c=d["vt"],d["channel"];busy=bool(frozen["occupancy"][c]);power=d["power_mw"]
                noise=float(frozen["noise_mw"][c])
                interference=float(frozen["pu_to_vt_interference_mw"][v,c]) if busy else 0.
                rate=float(frozen["bandwidth_mhz"][c])*np.log2(1+power*float(frozen["gain_bs_true"][v,c])/(noise+interference))
                if d["mode"]=="overlay" and busy:
                    rate=0.
                pu_interference=power*float(frozen["gain_pu_true"][v,c])
                violation=busy and (d["mode"]=="overlay" or pu_interference>float(frozen["pu_tolerance_mw"][c]))
                grant=dict(grant_id=len(self.grants)+1,decision_id=d["decision_id"],cycle_id=d["cycle_id"],
                    packet_id=d["packet_id"],vt=v,channel=c,mode=d["mode"],power_mw=power,
                    start_us=self.clock.now_us,end_us=end,rate_mbps=float(rate),served_bits=0.,settled=False,
                    pu_interference_mw=pu_interference,pu_access_violation=bool(violation),
                    pu_interference_violation=bool(busy and pu_interference>float(frozen["pu_tolerance_mw"][c])))
                self.grants.append(grant)
                outcome["transmissions"]+=1;outcome["violation"][v]=bool(violation)
                outcome["pu_violating_channels"]+=int(grant["pu_interference_violation"])
                def settle(grant=grant,v=v,c=c):
                    amount=self.packets.serve(v,grant["rate_mbps"],grant["start_us"],end,
                        grant_id=grant["grant_id"],channel=c)
                    grant["served_bits"]=amount;grant['settled']=True;outcome["served_bits"][v]+=amount
                    self.clock.note("grant_settled",**grant)
                self.clock.at(end,"grant_settlement",settle,phase=0)
            self.clock.note("mac_round",slot=slot,eligible_requests=len(legal),grants=len(winners),gate_us=self.clock.now_us)
        def finish_slot():
            self.mac.end_slot()
            self.previous_proxy=self.mac.proxy.copy();self.previous_result=self.mac.last_result.copy()
            self.previous_rate=frozen["rate_mbps"].copy()
            after=self.packets.drop_counts
            outcome["drops"]=[a-b for a,b in zip(after,before)]
            reward=self.entry["reward"]
            raw=(reward["service"]*np.asarray(outcome["served_bits"])/self.packets.size_bits-
                reward["drop"]*np.asarray(outcome["drops"])-reward["contention"]*np.asarray(outcome["contention"])-
                reward["violation"]*np.asarray(outcome["violation"])-
                reward["queue"]*np.array([len(q) for q in self.packets.queues])/self.packets.capacity)
            outcome["rewards"]=np.clip(raw,*reward["clip"]).tolist()
            outcome["settled"]=True
            if hasattr(self.selector,'on_settled'):
                self.selector.on_settled(outcome)
        # Existing completions/settlement precede physical arrivals; BS still sees
        # only the previous completed row. Current local sensing is separate.
        if self.current is not None:
            self.g.feed_completed(self.current,slot-1,boundary_callback=local_world)
        else:
            self.clock.at(start,"local_world_arrivals",local_world,phase=1)
            self.clock.run(start)
        self.clock.at(start,"decision_round_release",release_round,phase=5)
        # Added after gate scheduling but settle callbacks are created later; phase1
        # ensures all phase0 grant settlements precede reward/feedback finalization.
        self.clock.at(end,"slot_finalization",finish_slot,phase=1)
        self.clock.run(start)
        self.current=frozen;self.last_slot=slot
        self.clock.run(end,inclusive=False)
        return outcome

    def finish(self):
        """Settle the last observed slot, without generating future reports/actions."""
        if not self.finished and self.current is not None:
            # The last completed row is legitimate history for pending jobs at
            # the closing boundary. No next-slot reports/ticks/arrivals release.
            self.g.feed_completed(self.current,self.last_slot,emit_periodic=False)
            self.finished=True

    def summary(self, start_us=0):
        if hasattr(self,'metric_store'):return self.metric_store.summary(self,start_us)
        end=(self.last_slot+1)*1000
        scored_count=busy=transmissions=violations=pu_interference=0
        vt_bits=np.zeros(self.n)
        reason_counts={reason:0 for reason in ("cpu_busy","cpu_deadline","backoff","queue_empty","no_legal_action","autonomous_no_access")}
        for r in self.slots:
            if start_us<=r['start_us']<end:
                scored_count+=1;busy+=r['busy_channels'];transmissions+=r['transmissions']
                violations+=sum(r['violation']);pu_interference+=r['pu_violating_channels']
                vt_bits+=r['served_bits']
                for reason in r['forced_reasons']:
                    if reason in reason_counts:reason_counts[reason]+=1
        decision_count=misses=cancellations=0
        for d in self.decisions:
            if start_us<=d['release_us']<end:
                decision_count+=1;misses+=d['status']=='deadline_miss';cancellations+=d['status']=='cancelled'
        fairness=float(vt_bits.sum()**2/(self.n*np.sum(vt_bits**2))) if np.any(vt_bits) else None
        return dict(level="W4_only",research_evidence=False,preflight_passed=False,
            actor=self.selector.name,budget_kind=self.g.budget_kind,decision_budget_us=self.decision_us,
            schema=state_spec(self.m),slots=len(self.slots),scored_slots=scored_count,
            packets=self.packets.summary(start_us,end),mac=self.mac.summary(start_us,end),
            decisions=len(self.decisions),cohort_decisions=decision_count,
            cpu_busy_slots=reason_counts['cpu_busy'],deadline_miss=misses,cancellations=cancellations,
            no_access_reason_counts=reason_counts,
            per_vt_served_bits=vt_bits.tolist(),jain_fairness=fairness,
            transmissions=transmissions,pu_access_violations=violations,
            pu_access_violation_rate=violations/transmissions if transmissions else None,
            busy_channel_slots=busy,pu_interference_violations=pu_interference,
            pu_interference_violation_rate=pu_interference/busy if busy else None,
            guidance=self.g.summary())
