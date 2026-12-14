"""Explicit denominators and packet conservation, streamed per episode."""
import numpy as np
from ..protocol import array_hash


class EpisodeMetrics:
    def __init__(self,trace,keep_slots=False):
        self.slots=0;self.served=np.zeros(10);self.generated=np.zeros(10,int);self.dropped=np.zeros(10,int)
        self.completed=np.zeros(10,int);self.transmitted=0;self.access_violations=0;self.channel_violations=0
        self.busy_channels=0;self.channel_slots=0;self.attempted=0;self.contention_lost=0
        self.reward=0.;self.pu_rate=0.;self.vt_rate=0.;self.overlay_bits=0.;self.underlay_bits=0.
        self.queue_sum=np.zeros(10);self.hol_sum=np.zeros(10);self.rows=[] if keep_slots else None
        self.trace=trace;self.action_hash_parts=[]

    def add(self,record):
        self.slots+=1;self.served+=record["served_bits"]
        for attr,key in (("generated","packet_generated"),("dropped","packet_dropped"),("completed","packet_completed")):
            setattr(self,attr,getattr(self,attr)+record[key])
        for attr,key in (("transmitted","transmitted"),("access_violations","pu_access_violation"),
                         ("channel_violations","pu_violation_per_channel"),("busy_channels","pu_busy_channels"),
                         ("attempted","attempted"),("contention_lost","contention_lost")):
            setattr(self,attr,getattr(self,attr)+int(np.sum(record[key])))
        self.channel_slots+=len(record["pu_violation_per_channel"])
        self.reward+=float(np.sum(record["rewards"]));self.pu_rate+=record["system_pu_throughput"]
        self.vt_rate+=record["system_vt_throughput"]
        self.overlay_bits+=float(record["served_bits"][record["overlay_transmitted"]].sum())
        self.underlay_bits+=float(record["served_bits"][record["underlay_transmitted"]].sum())
        self.queue_sum+=record["queue_lengths"];self.hol_sum+=record["hol_age_slots"]
        self.action_hash_parts.append(np.asarray(record["action_indices"],np.int16))
        if self.rows is not None:
            self.rows.append({k:np.asarray(record[k]).copy() for k in (
                "action_indices","served_bits","rewards","packet_generated","packet_dropped","packet_completed",
                "transmitted","pu_access_violation","pu_violation_per_channel","pu_busy_channels","actual_interference_mw",
                "pu_threshold_mw","queue_lengths","hol_age_slots","contention_lost","overlay_transmitted","underlay_transmitted")})

    def finish(self,env):
        if not self.slots:raise ValueError("empty scored episode")
        queued=np.array([len(q) for q in env.queues]);residual=np.array([sum(packet[0] for packet in q) for q in env.queues])
        # Intermediate training-prefix stop has already enqueued the next arrivals.
        np.testing.assert_array_equal(env.generated_packets,env.dropped_packets+env.completed_packets+queued)
        np.testing.assert_allclose(env.generated_packets*32000,env.dropped_packets*32000+self.served+residual,rtol=0,atol=1e-5)
        seconds=self.slots*.001;goodput=self.served.sum()/seconds/1e6
        source=self.trace.dqi_source_slot[:self.slots]
        return {"scored_slots":self.slots,"seconds":seconds,"goodput_mbps":float(goodput),
            "generated_packets":int(self.generated.sum()),"dropped_packets":int(self.dropped.sum()),
            "completed_packets":int(self.completed.sum()),"plr":float(self.dropped.sum()/max(self.generated.sum(),1)),
            "served_bits":float(self.served.sum()),"transmitted_count":self.transmitted,
            "pu_access_violation_count":self.access_violations,"pu_access_violation_rate":self.access_violations/max(self.transmitted,1),
            "pu_interference_violation_count":self.channel_violations,"total_channel_slots":self.channel_slots,
            "pu_active_channel_slots":self.busy_channels,"pu_interference_violation_rate":self.channel_violations/max(self.channel_slots,1),
            "pu_interference_violation_rate_active":self.channel_violations/max(self.busy_channels,1),
            "attempted_count":self.attempted,"contention_lost_count":self.contention_lost,
            "overlay_goodput_mbps":self.overlay_bits/seconds/1e6,"underlay_goodput_mbps":self.underlay_bits/seconds/1e6,
            "mean_reward":self.reward/(self.slots*10),"system_vt_potential_rate_mbps":self.vt_rate/self.slots,
            "system_pu_throughput_mbps":self.pu_rate/self.slots,"mean_queue_by_vehicle":(self.queue_sum/self.slots).tolist(),
            "mean_hol_slots_by_vehicle":(self.hol_sum/self.slots).tolist(),"generated_by_vehicle":self.generated.tolist(),
            "dropped_by_vehicle":self.dropped.tolist(),"completed_by_vehicle":self.completed.tolist(),
            "served_bits_by_vehicle":self.served.tolist(),"goodput_by_vehicle":(self.served/seconds/1e6).tolist(),
            "queued_packets_end":queued.tolist(),"residual_bits_end":residual.tolist(),
            "book_generated_by_vehicle":env.generated_packets.tolist(),
            "book_dropped_by_vehicle":env.dropped_packets.tolist(),"book_completed_by_vehicle":env.completed_packets.tolist(),
            "packet_book_scope":"environment counters; an intermediate prefix includes already enqueued next-slot arrivals",
            "packet_count_conserved":True,"packet_bits_conserved":True,
            "DQI_cold_start_slot_fraction":float((source<0).mean()),
            "actions_hash":array_hash({"actions":np.stack(self.action_hash_parts)})}

    def slot_arrays(self):
        if self.rows is None:raise ValueError("slot logging disabled")
        return {k:np.stack([r[k] for r in self.rows]) for k in self.rows[0]}
