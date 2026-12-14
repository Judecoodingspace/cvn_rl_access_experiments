"""Exact schema-based payload ceiling, independent of latency/traffic outcomes."""
from . import protocol


def episode_bound(n,slots):
    # Last boundary only settles history: it emits no next-round reports/ticks.
    ticks=(slots-1)//10
    cap=1+ticks;dqi=max(0,ticks-19);theta=max(0,ticks-4)
    telemetry=n*ticks;cam=n*((slots-1)//100)
    server=telemetry+cap+dqi+theta
    recipients=n*(cap+dqi+theta)
    control=telemetry+cam+n*cap+dqi+theta
    # Each vehicle can produce at most one decision, arrival and new MAC cycle per slot.
    terms=dict(decision_worker=n*slots*72,packet_samples=n*slots*4*16,cycle_samples=n*slots*3*16,
        control_messages=control*88,vt_rx_and_receipts=recipients*(72+64),server_worker_and_snapshots=server*(72+40))
    return dict(n=n,slots=slots,numeric_payload_upper_bytes=sum(terms.values()),terms=terms,
        episode_metadata_allowance_bytes=2*1024**2,
        total_planning_upper_bytes=sum(terms.values())+2*1024**2)


def formal_bound(entry):
    by_id={c['condition_id']:c for c in protocol.conditions(entry)};b=entry['rl_budget']
    totals=dict(training=0,own_evaluation=0,cross_evaluation=0);numeric=0;episodes=0;vt_slots=0
    for task in protocol.task_matrix(entry):
        if task['stage']!='formal' or task['task_kind'] not in {'train_rl','cross_eval'}:continue
        n=by_id[task['case_id']]['num_vehicles']
        scopes=([('training',b['train_slots'],1),('own_evaluation',b['warmup_slots']+b['scored_slots'],b['eval_episodes'])]
                if task['task_kind']=='train_rl' else [('cross_evaluation',b['warmup_slots']+b['scored_slots'],b['eval_episodes'])])
        for name,slots,repeats in scopes:
            bound=episode_bound(n,slots);totals[name]+=repeats*bound['total_planning_upper_bytes']
            numeric+=repeats*bound['numeric_payload_upper_bytes'];episodes+=repeats;vt_slots+=n*slots*repeats
    return dict(formal_episodes=episodes,formal_vt_slots=vt_slots,numeric_payload_upper_bytes=numeric,
        per_scope_planning_bytes=totals,all_episode_planning_upper_bytes=sum(totals.values()),
        assumptions=['one decision/arrival/new cycle maximum per VT-slot',
            'fixed 10ms guidance/telemetry and 100ms CAM; no duplicate aggregation job per received telemetry',
            'int64 schemas in metrics.py: terminal historical rows reduced once',
            '2MiB metadata allowance per episode; optional validation/debug runs are budgeted separately',
            'bound applies to numeric retention only, not unbounded failed/debug attempt accumulation or offline datasets'])
