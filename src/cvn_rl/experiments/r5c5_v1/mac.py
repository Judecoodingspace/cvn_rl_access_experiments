"""Per-HOL access cycles; controlled priority or explicit slotted collisions."""
import numpy as np


class MAC:
    def __init__(self, packets, mode, settings, seed):
        if mode not in {"priority_winner", "slotted_random_backoff"}:
            raise ValueError("unknown MAC mode")
        self.packets, self.mode, self.settings = packets, mode, settings
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4d4143]))
        n = len(packets.queues)
        self.active = [None]*n
        self.wait = np.zeros(n, dtype=int)
        self.last_result = np.zeros(n, dtype=int)
        self.last_channel = np.full(n, -1, dtype=int)
        self.proxy = None
        self.cycles, self.attempts, self.backoffs = [], [], []
        self.skipped = []

    def begin_slot(self, slot, channels):
        self.slot = slot
        self.proxy = np.zeros((len(self.active), channels), np.float32)
        self.last_result.fill(0)
        self.skipped = [v for v,w in enumerate(self.wait) if w>0]
        for v in range(len(self.active)):
            row = self.packets.hol(v)
            cycle = self.active[v]
            if cycle and (row is None or row["packet_id"] != cycle["packet_id"]):
                cycle.update(status="hol_changed", end_us=slot*1000)
                self.active[v] = None; self.wait[v] = 0

    def end_slot(self):
        for v in self.skipped:
            if self.wait[v] > 0:
                self.wait[v] -= 1
                self.backoffs.append(dict(vt=v, slot=self.slot, remaining=int(self.wait[v])))

    def submit(self, request):
        v = request["vt"]
        row = self.packets.hol(v)
        if row is None or row["packet_id"] != request["packet_id"] or self.wait[v]>0:
            raise ValueError("ineligible HOL/backoff request")
        cycle = self.active[v]
        if cycle is None:
            cycle = dict(cycle_id=len(self.cycles)+1, vt=v, packet_id=row["packet_id"],
                         first_release_us=request["release_us"], first_start_us=request["start_us"],
                         first_complete_us=request["complete_us"], first_submit_us=request["complete_us"],
                         first_grant_us=None, failures=0, attempts=0, status="pending", end_us=None)
            self.cycles.append(cycle); self.active[v] = cycle
        request["cycle_id"] = cycle["cycle_id"]
        self.last_channel[v] = request["channel"]
        return cycle

    def arbitrate(self, requests, now_us, priority):
        """Requests already passed CPU/HOL/cap checks. Cancelled work is absent."""
        groups = {}
        if len({r["vt"] for r in requests})!=len(requests):
            raise ValueError("one request per VT per round required")
        for request in requests:
            cycle = self.active[request["vt"]]
            if cycle is None or cycle["cycle_id"] != request["cycle_id"]:
                raise ValueError("request cycle mismatch")
            groups.setdefault(request["channel"], []).append(request)
        grants = []
        for channel in sorted(groups):
            group = groups[channel]
            winner = (max(group, key=lambda r: (float(priority[r["vt"],channel]),-r["vt"]))
                      if self.mode=="priority_winner" or len(group)==1 else None)
            for request in group:
                v=request["vt"]; cycle=self.active[v]; success=request is winner
                cycle["attempts"] += 1
                self.packets.hol(v)["mac_attempts"] += 1
                self.packets.hol(v)["mac_retries"] += int(cycle["attempts"]>1)
                attempt=dict(vt=v, channel=channel, slot=self.slot, time_us=now_us,
                             cycle_id=cycle["cycle_id"], packet_id=cycle["packet_id"],
                             decision_id=request["decision_id"], attempt=cycle["attempts"],
                             result="grant" if success else "failure")
                self.attempts.append(attempt)
                self.last_result[v] = 1 if success else -1
                self.proxy[v,channel] = 0 if success else 1
                if success:
                    cycle.update(status="granted", first_grant_us=now_us, end_us=now_us)
                    self.active[v]=None; self.wait[v]=0; grants.append(request)
                elif self.mode=="slotted_random_backoff":
                    before=cycle["failures"]; cycle["failures"] += 1
                    if cycle["attempts"] >= self.settings["maximum_attempts_per_cycle"]:
                        self.packets.drop_hol(v,cycle["packet_id"],now_us)
                        cycle.update(status="retry_drop", end_us=now_us)
                        self.active[v]=None; self.wait[v]=0
                    else:
                        cw=min(self.settings["cw_min"]*2**before,self.settings["cw_max"])
                        self.wait[v]=int(self.rng.integers(cw))
                        attempt.update(cw=cw, draw=int(self.wait[v]))
        return grants

    def summary(self, start_us, end_us, timeout_us=10000):
        cohort_count=timeout=unknown=terminated=granted=retry_drop=other=pending=0
        latency=[];request_latency=[];retries=[]
        for r in self.cycles:
            if not start_us<=r['first_release_us']<end_us:continue
            cohort_count+=1;retries.append(max(0,r['attempts']-1))
            granted+=r['status']=='granted';retry_drop+=r['status']=='retry_drop';pending+=r['status']=='pending'
            other+=r['status'] not in {'pending','granted','retry_drop'}
            if r['status']=='granted':
                latency.append(r['first_grant_us']-r['first_release_us'])
                request_latency.append(r['first_grant_us']-r['first_submit_us'])
            if r["first_grant_us"] is not None:
                timeout += r["first_grant_us"]-r["first_release_us"]>timeout_us
            elif (r["end_us"] if r["end_us"] is not None else end_us)-r["first_release_us"]>=timeout_us:
                timeout += 1
            elif r["status"]=="pending":
                unknown += 1
            else:
                terminated += 1
        attempts=failures=0;packet_attempts=[];packet_retries=[]
        for r in self.attempts:
            if start_us<=r['time_us']<end_us:attempts+=1;failures+=r['result']=='failure'
        for r in self.packets.records:
            if start_us<=r['arrival_us']<end_us:packet_attempts.append(r['mac_attempts']);packet_retries.append(r['mac_retries'])
        return dict(cycles=len(self.cycles), total_attempts=len(self.attempts), attempts=attempts, failures=failures,
            retries_per_cycle=retries,attempts_per_packet=packet_attempts,retries_per_packet=packet_retries,
            contention_loss=failures/attempts if attempts else None,
            backoff_skipped_slots=sum(start_us<=r["slot"]*1000<end_us for r in self.backoffs), cohort_cycles=cohort_count,
            cohort_granted=granted,cohort_retry_drop=retry_drop,cohort_other_terminated=other,cohort_right_censored=pending,
            timeout_count=int(timeout), timeout_unknown=unknown, terminated_before_timeout=terminated,
            timeout_known_denominator=cohort_count-unknown,
            timeout_rate=timeout/(cohort_count-unknown) if cohort_count>unknown else None,
            decision_to_access_us=latency,
            request_to_access_us=request_latency)
