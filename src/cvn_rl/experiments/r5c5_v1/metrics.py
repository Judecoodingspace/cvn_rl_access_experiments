"""Incremental episode metrics and exact integer samples, without historical JSON.

Only terminal records retire. Real queues/closures remain owned by the simulator.
The observation horizon is fixed when constructing the store, so terminal packet
and cycle records can be reduced once while retaining cohort/censor semantics.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import numpy as np
from . import protocol
from .schema import state_spec


def trajectory_update(digests,name,index,row):
    """Optional validation evidence; deliberately excluded from normal training."""
    if name not in {'decisions','slots','grants','packets','mac_cycles','replay_transitions'}:return
    keys={'decisions':('decision_id','vt','slot','release_us','start_us','complete_us','projected_finish_us',
        'requested_action','effective_action','status','packet_id','cycle_id','cancel_reason','channel','mode','power_mw'),
        'slots':('slot','settled','served_bits','drops','contention','violation','requested_actions','effective_actions',
                 'decision_ids','forced_reasons','cancel_reasons','rewards'),
        'grants':tuple(k for k in row), 'packets':tuple(k for k in row),
        'mac_cycles':tuple(k for k in row),'replay_transitions':tuple(k for k in row)}[name]
    digest=digests.setdefault(name,hashlib.sha256())
    digest.update(struct.pack('<Q',index))
    digest.update(json.dumps({k:row.get(k) for k in keys},sort_keys=True,separators=(',',':'),allow_nan=False).encode())


class NumericTable:
    def __init__(self,folder,name,columns,base_dir):
        self.path=folder/f'{name}.i64';self.columns=tuple(columns);self.count=0;self.base_dir=base_dir
        self.handle=self.path.open('xb',buffering=65536);self.encoder=struct.Struct('<'+'q'*len(columns))

    def append(self,*values):
        if len(values)!=len(self.columns):raise ValueError('numeric column mismatch')
        self.handle.write(self.encoder.pack(*(int(v) for v in values)));self.count+=1

    def descriptor(self,*,samples=False):
        self.handle.flush()
        result=dict(kind='r5c5_numeric_i64_v1',base_dir=self.base_dir,path='metrics/'+self.path.name,
            columns=list(self.columns),dtype='<i8',rows=self.count)
        if samples:
            values=self.values()
            result['statistics']=dict(samples=len(values),p50=float(np.quantile(values,.5)) if len(values) else None,
                p95=float(np.quantile(values,.95)) if len(values) else None,mean=float(values.mean()) if len(values) else None)
        return result

    def values(self):
        self.handle.flush()
        data=np.fromfile(self.path,dtype='<i8').reshape(-1,len(self.columns))
        if not len(data):return np.empty(0,np.int64)
        return data[np.argsort(data[:,0],kind='stable'),1]


def read_samples(reference,root):
    if not isinstance(reference,dict) or reference.get('kind')!='r5c5_numeric_i64_v1':return np.asarray(reference)
    root=Path(root).resolve();path=(root/reference['base_dir']/reference['path']).resolve()
    if not path.is_relative_to(root):raise ValueError('numeric sample escapes experiment root')
    data=np.fromfile(path,dtype=reference['dtype']).reshape(-1,len(reference['columns']))
    if len(data)!=reference['rows']:raise ValueError('numeric sample row count')
    return data[np.argsort(data[:,0],kind='stable'),1] if len(data) else np.empty(0,np.int64)


class MetricJournal:
    def __init__(self,store,name,ready,initial=()):
        self.store,self.name,self.ready=store,name,ready
        self.pending={};self.count=self.peak_pending=0
        for row in initial:self.append(row)
    def append(self,row):
        if self.store.finalized:raise ValueError('metrics already finalized')
        self.pending[self.count]=row;self.count+=1;self.peak_pending=max(self.peak_pending,len(self.pending))
    def __len__(self):return self.count
    def __iter__(self):raise RuntimeError('metrics history was reduced; use incremental summary or exact sample references')
    def __getitem__(self,index):
        if index<0:index+=self.count
        if index not in self.pending:raise RuntimeError('historical metric row was retired')
        return self.pending[index]
    def flush(self,now_us,force=False):
        done=[]
        for index,row in self.pending.items():
            if force or self.ready(row,now_us):
                self.store.consume(self.name,index,row)
                if self.store.verify_trajectory:trajectory_update(self.store.digests,self.name,index,row)
                done.append(index)
        for index in done:del self.pending[index]


class MetricsStore:
    def __init__(self,folder,root,*,start_us,end_us,verify_trajectory=False):
        self.folder=Path(folder);self.root=Path(root).resolve()
        self.folder.mkdir(parents=True,exist_ok=True)
        self.numeric=self.folder/'metrics';self.numeric.mkdir(exist_ok=False)
        self.base_dir=self.folder.resolve().relative_to(self.root).as_posix()
        if not 0<=start_us<=end_us:raise ValueError('fixed ordered metrics horizon required')
        self.start,self.end=start_us,end_us;self.verify_trajectory=verify_trajectory
        self.journals=[];self.tables={};self.digests={};self.peak_live=0;self.closed=self.finalized=False
        self.packet=Counter();self.mac=Counter();self.environment=Counter();self.link=Counter();self.guidance=Counter()
        self.reasons=Counter();self.vt_bits=None;self.max_inputs=Counter()
    def journal(self,name,ready=lambda r,t:True,initial=()):
        if any(j.name==name for j in self.journals):raise ValueError('duplicate journal')
        value=MetricJournal(self,name,ready,initial);self.journals.append(value);return value
    def table(self,name,columns):
        if name not in self.tables:self.tables[name]=NumericTable(self.numeric,name,columns,self.base_dir)
        if self.tables[name].columns!=tuple(columns):raise ValueError('numeric schema changed')
        return self.tables[name]
    def sample(self,name,index,value):self.table(name,('ordinal','value')).append(index,value)
    def samples(self,name):return self.table(name,('ordinal','value')).descriptor(samples=True)
    def scored(self,time):return self.start<=time<self.end
    def flush(self,now_us,*,force=False):
        if self.finalized:return
        self.peak_live=max(self.peak_live,sum(len(j.pending) for j in self.journals))
        for journal in self.journals:journal.flush(now_us,force)
    def count(self,name):return next((len(j) for j in self.journals if j.name==name),0)

    def consume(self,name,index,r):
        if name=='packets':
            p=self.packet
            for source,target in [('served_bits','served'),('discarded_bits','discarded'),('remaining_bits','remaining'),('original_bits','original')]:p[target]+=r[source]
            p[r['status']]+=1
            if self.scored(r['arrival_us']):
                p['cohort']+=1;p['cohort_bits']+=r['original_bits'];p['cohort_'+r['status']]+=1
                p['overflow']+=r['drop_reason']=='overflow';p['retry']+=r['drop_reason']=='mac_retry'
                if r['first_tx_us'] is not None:self.sample('packet_first_tx_us',index,r['first_tx_us']-r['arrival_us'])
                if r['status']=='completed':self.sample('packet_completion_us',index,r['completion_us']-r['arrival_us'])
                self.sample('packet_attempts',index,r['mac_attempts']);self.sample('packet_retries',index,r['mac_retries'])
        elif name=='service_pieces':
            self.packet['window_bits']+=max(0.,min(r['cumulative_bits'],(self.end-r['grant_start_us'])*r['rate_mbps'])-
                max(r['preceding_bits'],(self.start-r['grant_start_us'])*r['rate_mbps']))
        elif name=='mac_cycles':
            if not self.scored(r['first_release_us']):return
            m=self.mac;m['cohort']+=1;m[r['status']]+=1
            self.sample('cycle_retries',index,max(0,r['attempts']-1))
            if r['status']=='granted':
                self.sample('decision_to_access_us',index,r['first_grant_us']-r['first_release_us'])
                self.sample('request_to_access_us',index,r['first_grant_us']-r['first_submit_us'])
            if r['first_grant_us'] is not None:m['timeout']+=r['first_grant_us']-r['first_release_us']>10000
            elif (r['end_us'] if r['end_us'] is not None else self.end)-r['first_release_us']>=10000:m['timeout']+=1
            elif r['status']=='pending':m['unknown']+=1
            else:m['terminated']+=1
        elif name=='mac_attempts':
            if self.scored(r['time_us']):self.mac['attempts']+=1;self.mac['failures']+=r['result']=='failure'
        elif name=='backoff_slots':self.mac['backoff']+=self.scored(r['slot']*1000)
        elif name=='slots':
            if not r['settled']:raise ValueError('cannot retire unsettled physical slot')
            if self.scored(r['start_us']):
                e=self.environment;e['slots']+=1;e['busy']+=r['busy_channels'];e['transmissions']+=r['transmissions']
                e['violations']+=sum(r['violation']);e['pu_interference']+=r['pu_violating_channels']
                self.vt_bits+=r['served_bits'];self.reasons.update(reason for reason in r['forced_reasons'] if reason)
        elif name=='decisions':
            if self.scored(r['release_us']):
                self.environment['decisions']+=1;self.environment['misses']+=r['status']=='deadline_miss'
                self.environment['cancellations']+=r['status']=='cancelled'
        elif name=='control_messages':
            l=self.link;l['offered_bits']+=r['bits'];l['received']+=r['status']=='received'
            l['transmitted_bits']+=r['bits'] if r['status'] in {'transmitted','received'} else 0
            for field,value in [('messages',1),('bits',r['bits']),('received',int(r['status']=='received'))]:
                l[f'{r["direction"]}_{r["kind"]}_{field}']+=value
            self.table('control_'+r['kind'],('message_id','enqueue_us','tx_start_us','tx_end_us','arrival_us','bits',
                'tx_wait_us','tx_duration_us','propagation_us','stack_delay_us','received')).append(
                r['message_id'],r['enqueue_us'],r.get('tx_start_us',-1),r.get('tx_end_us',-1),r.get('arrival_us',-1),r['bits'],
                r.get('tx_wait_us',-1),r.get('tx_duration_us',-1),r.get('propagation_us',-1),r.get('stack_delay_us',-1),r['status']=='received')
        elif name=='guidance_receipts':
            self.guidance['theta_expired']+=r['theta_target_expired']
            self.table('receipt_'+r['kind'],('vt','sequence','message_id','source_us','arrival_us','available_us','source_age_us','theta_target_expired')).append(
                *(r[k] for k in ('vt','sequence','message_id','source_us','arrival_us','available_us','source_age_us','theta_target_expired')))
        elif name=='server_snapshots':
            component=r['component']
            self.max_inputs[component]=max(self.max_inputs[component],r.get('input_messages',0))
            if component in {'dqi','occupancy'} and r['source_upper_us']>=r['origin_us']:raise AssertionError('future predictor source')
            self.table('snapshot_'+component,('start_us','origin_us','source_upper_us','source_lower_us','input_messages')).append(
                r['start_us'],r.get('origin_us',-1),r.get('source_upper_us',-1),r.get('source_lower_us',-1),r.get('input_messages',0))
        elif name.startswith('worker_'):
            vt=-1 if name=='worker_server' else int(name.removeprefix('worker_vt'))
            role='server' if vt==-1 else 'vt'
            self.table(f'worker_{role}_{r["component"]}',('vt','release_us','first_release_us','start_us','finish_us','queue_wait_us','duration_us','completed','deadline_miss')).append(
                vt,r['release_us'],r['first_release_us'],r['start_us'],r['finish_us'],r['queue_wait_us'],r['duration_us'],
                r.get('completion_status')=='completed',r.get('completion_status')=='deadline_miss')

    def packet_summary(self):
        p=self.packet
        if not math.isclose(p['original'],p['served']+p['discarded']+p['remaining'],abs_tol=1e-6,rel_tol=1e-12):raise AssertionError('bit conservation failed')
        if self.count('packets')!=p['completed']+p['dropped']+p['pending']:raise AssertionError('packet conservation failed')
        return dict(generated=self.count('packets'),completed=p['completed'],dropped=p['dropped'],pending=p['pending'],
            generated_bits=p['original'],served_bits=p['served'],discarded_bits=p['discarded'],remaining_bits=p['remaining'],
            packet_conservation_passed=True,bit_conservation_passed=True,cohort_packets=p['cohort'],cohort_completed=p['cohort_completed'],
            cohort_dropped=p['cohort_dropped'],cohort_right_censored=p['cohort_pending'],cohort_overflow=p['overflow'],cohort_mac_retry=p['retry'],
            cohort_plr=p['cohort_dropped']/p['cohort'] if p['cohort'] else None,window_served_bits=p['window_bits'],
            cohort_unfinished_ratio=p['cohort_pending']/p['cohort'] if p['cohort'] else None,
            window_offered_mbps=p['cohort_bits']/(self.end-self.start) if self.end>self.start else None,
            window_goodput_mbps=p['window_bits']/(self.end-self.start) if self.end>self.start else None,
            first_tx_latencies_us=self.samples('packet_first_tx_us'),completion_latencies_us=self.samples('packet_completion_us'))

    def mac_summary(self):
        m=self.mac;known=m['cohort']-m['unknown']
        return dict(cycles=self.count('mac_cycles'),total_attempts=self.count('mac_attempts'),attempts=m['attempts'],failures=m['failures'],
            retries_per_cycle=self.samples('cycle_retries'),attempts_per_packet=self.samples('packet_attempts'),retries_per_packet=self.samples('packet_retries'),
            contention_loss=m['failures']/m['attempts'] if m['attempts'] else None,backoff_skipped_slots=m['backoff'],
            cohort_cycles=m['cohort'],cohort_granted=m['granted'],cohort_retry_drop=m['retry_drop'],
            cohort_other_terminated=m['cohort']-m['granted']-m['retry_drop']-m['pending'],cohort_right_censored=m['pending'],
            timeout_count=m['timeout'],timeout_unknown=m['unknown'],terminated_before_timeout=m['terminated'],
            timeout_known_denominator=known,timeout_rate=m['timeout']/known if known else None,
            decision_to_access_us=self.samples('decision_to_access_us'),request_to_access_us=self.samples('request_to_access_us'))

    def summary(self,env,start_us):
        if start_us!=self.start or (env.last_slot+1)*1000!=self.end or not env.finished:raise ValueError('metrics summary requires the fixed finalized observation window')
        self.flush(self.end,force=True);self.finalized=True
        e=self.environment;g=env.g;l=self.link
        link=dict(messages=self.count('control_messages'),offered_bits=l['offered_bits'],transmitted_bits=l['transmitted_bits'],
            received_messages=l['received'],undelivered_messages=self.count('control_messages')-l['received'],
            queued_bits_at_end=g.link.queued_bits,peak_queued_bits=g.link.peak_backlog_bits,stack_delay_us=g.link.stack,ideal=g.link.ideal)
        guidance=dict(num_vehicles=g.n,num_channels=g.m,clock_us=g.clock.now_us,control_link=link,server_jobs=self.count('worker_server'),
            server_coalesced=g.server.coalesced,guidance_receipts=self.count('guidance_receipts'),theta_expired_receipts=self.guidance['theta_expired'],
            decoded_report_revision=g.reports.revision,pending_encoded_uplink_messages=sum(len(v) for v in g.incoming.values()),
            stale_vt_receipts=g.stale_rx,budget_kind=g.budget_kind)
        fairness=float(self.vt_bits.sum()**2/(env.n*np.sum(self.vt_bits**2))) if np.any(self.vt_bits) else None
        reasons={r:self.reasons[r] for r in ('cpu_busy','cpu_deadline','backoff','queue_empty','no_legal_action','autonomous_no_access')}
        return dict(level='W4_only',research_evidence=False,preflight_passed=False,actor=env.selector.name,budget_kind=g.budget_kind,
            decision_budget_us=env.decision_us,schema=state_spec(env.m),slots=self.count('slots'),scored_slots=e['slots'],
            packets=self.packet_summary(),mac=self.mac_summary(),decisions=self.count('decisions'),cohort_decisions=e['decisions'],
            cpu_busy_slots=reasons['cpu_busy'],deadline_miss=e['misses'],cancellations=e['cancellations'],no_access_reason_counts=reasons,
            per_vt_served_bits=self.vt_bits.tolist(),jain_fairness=fairness,transmissions=e['transmissions'],pu_access_violations=e['violations'],
            pu_access_violation_rate=e['violations']/e['transmissions'] if e['transmissions'] else None,
            busy_channel_slots=e['busy'],pu_interference_violations=e['pu_interference'],
            pu_interference_violation_rate=e['pu_interference']/e['busy'] if e['busy'] else None,guidance=guidance)

    def seal(self,now_us):
        if not self.finalized:raise ValueError('summary must finalize metrics before seal')
        tables={name:table.descriptor(samples=table.columns==('ordinal','value')) for name,table in self.tables.items()}
        for table in self.tables.values():table.handle.close()
        self.closed=True
        manifest=dict(mode='metrics',observation_start_us=self.start,observation_end_us=self.end,
            numeric_tables=tables,files={p.name:protocol.file_hash(p) for p in self.numeric.glob('*.i64')},
            signaling_counters=dict(self.link),maximum_input_messages=dict(self.max_inputs),
            verification_digests={k:v.hexdigest() for k,v in self.digests.items()},
            records=sum(len(j) for j in self.journals),peak_live_records=self.peak_live,
            journals={j.name:dict(records=len(j),peak_live=j.peak_pending) for j in self.journals},
            limitations='Only historical logging is reduced. Live FIFO, packet/cycle/worker queues and censoring are unchanged.')
        protocol.write_json(self.folder/'metrics_manifest.json',manifest,self.root)
        size=sum(p.stat().st_size for p in self.numeric.glob('*'))+(self.folder/'metrics_manifest.json').stat().st_size
        return dict(mode='metrics',records=manifest['records'],peak_live_records=self.peak_live,journals=manifest['journals'],
            bytes=size,manifest='metrics_manifest.json',verification_digests=manifest['verification_digests'])
    def abort(self):
        if not self.closed:
            for table in self.tables.values():table.handle.close()
            self.closed=True
