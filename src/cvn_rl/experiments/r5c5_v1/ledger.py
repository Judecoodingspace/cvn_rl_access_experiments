"""SQLite historical ledgers; only records that can still change stay in RAM."""
import json
import sqlite3
from pathlib import Path


class Journal:
    def __init__(self, store, name, ready, initial=()):
        self.store,self.name,self.ready=store,name,ready
        self.pending={};self.count=0;self.peak_pending=0
        for row in initial:self.append(row)

    def append(self,row):
        self.pending[self.count]=row;self.count+=1
        self.peak_pending=max(self.peak_pending,len(self.pending))

    def __len__(self):return self.count

    def __getitem__(self,index):
        if index<0:index+=self.count
        if not 0<=index<self.count:raise IndexError(index)
        if index in self.pending:return self.pending[index]
        row=self.store.db.execute('SELECT payload FROM records WHERE journal=? AND ordinal=?',(self.name,index)).fetchone()
        if row is None:raise RuntimeError('journal hole')
        return json.loads(row[0])

    def __iter__(self):
        # Merge RAM holes and persisted rows without an O(history) index in RAM.
        pending=iter(sorted(self.pending.items()));item=next(pending,None)
        cursor=self.store.db.execute('SELECT ordinal,payload FROM records WHERE journal=? ORDER BY ordinal',(self.name,))
        for index,payload in cursor:
            while item is not None and item[0]<index:
                yield item[1];item=next(pending,None)
            yield json.loads(payload)
        while item is not None:
            yield item[1];item=next(pending,None)

    def flush(self,now_us,force=False):
        done=[]
        for index,row in self.pending.items():
            if force or self.ready(row,now_us):
                if self.store.verify_trajectory:
                    from .metrics import trajectory_update
                    trajectory_update(self.store.digests,self.name,index,row)
                self.store.db.execute('INSERT INTO records VALUES(?,?,?)',
                    (self.name,index,json.dumps(row,separators=(',',':'),allow_nan=False)))
                done.append(index)
        for index in done:del self.pending[index]


class LedgerStore:
    def __init__(self,path,*,verify_trajectory=False):
        self.verify_trajectory=verify_trajectory;self.digests={}
        self.path=Path(path)
        if self.path.exists():raise ValueError('new ledger attempt required; refusing overwrite')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE records(journal TEXT,ordinal INTEGER,payload TEXT,PRIMARY KEY(journal,ordinal))')
        self.journals=[];self.peak_live=0;self.closed=False

    def journal(self,name,ready=lambda row,now:True,initial=()):
        if any(j.name==name for j in self.journals):raise ValueError('duplicate journal')
        value=Journal(self,name,ready,initial);self.journals.append(value);return value

    def flush(self,now_us,*,force=False):
        self.peak_live=max(self.peak_live,sum(len(j.pending) for j in self.journals))
        for j in self.journals:j.flush(now_us,force)
        self.db.commit()

    def seal(self,now_us):
        self.flush(now_us,force=True)
        stats=dict(records=sum(len(j) for j in self.journals),peak_live_records=self.peak_live,
            journals={j.name:dict(records=len(j),peak_live=j.peak_pending) for j in self.journals},
            limitations='Live resource backlog is retained; FIFO overload is not bounded artificially.')
        if self.db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise AssertionError('SQLite integrity failed')
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        self.db.close();self.closed=True
        stats['bytes']=self.path.stat().st_size
        stats['mode']='full_debug'
        stats['verification_digests']={k:v.hexdigest() for k,v in self.digests.items()}
        return stats

    def abort(self):
        if not self.closed:
            self.db.rollback();self.db.close();self.closed=True


def attach(store,env):
    """Keep W3/W4 mutation semantics; retire only after the final mutation."""
    g=env.g
    if hasattr(store,'numeric'):
        import numpy as np
        env.metric_store=store;env.retain_decision_vectors=False;store.vt_bits=np.zeros(env.n)
    def replace(obj,attribute,name,ready):
        setattr(obj,attribute,store.journal(name,ready,getattr(obj,attribute)))
    replace(env,'decisions','decisions',lambda r,t:r['status'] not in {'running','submitted'} and r.get('projected_finish_us',t+1)<=t)
    replace(env,'grants','grants',lambda r,t:r['settled'])
    replace(env,'slots','slots',lambda r,t:r['settled'])
    replace(env.packets,'records','packets',lambda r,t:r['status']!='pending')
    replace(env.packets,'pieces','service_pieces',lambda r,t:True)
    replace(env.mac,'cycles','mac_cycles',lambda r,t:r['status']!='pending')
    replace(env.mac,'attempts','mac_attempts',lambda r,t:True)
    replace(env.mac,'backoffs','backoff_slots',lambda r,t:True)
    replace(g.link,'records','control_messages',lambda r,t:r['status']=='received')
    replace(g,'receipts','guidance_receipts',lambda r,t:True)
    replace(g,'snapshots','server_snapshots',lambda r,t:True)
    replace(g.clock,'ledger','event_ledger',lambda r,t:
        r['status'] in {'completed','failed'} or (r['status']=='observed' and
        (r['kind']!='worker_start' or 'completion_status' in r)))
    for worker in [g.server,*g.vt]:
        replace(worker,'jobs',f'worker_{worker.name}',lambda r,t:'completion_status' in r)
