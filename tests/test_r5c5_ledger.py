import json
import sqlite3
import numpy as np
from cvn_rl.experiments.r5c5_v1.ledger import LedgerStore,attach
from test_r5c5_mac_packets import environment,row,entry


def test_mutable_pending_out_of_order_and_disk_index(tmp_path):
    store=LedgerStore(tmp_path/'ledger.sqlite')
    journal=store.journal('j',lambda r,t:r['done'])
    pending=dict(value=1,done=False);journal.append(pending);journal.append(dict(value=2,done=True))
    store.flush(0)
    assert len(journal.pending)==1 and [r['value'] for r in journal]==[1,2]
    assert journal[-1]['value']==2
    pending.update(value=3,done=True);store.flush(1)
    assert not journal.pending and journal[0]['value']==3
    stats=store.seal(1)
    assert stats['records']==2
    with sqlite3.connect(f'file:{store.path}?mode=ro',uri=True) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'


def test_streaming_and_memory_ledgers_same_final_results(entry,tmp_path):
    mem=environment(entry,n=3);streamed=environment(entry,n=3)
    store=LedgerStore(tmp_path/'ledger.sqlite');attach(store,streamed)
    for slot in range(25):
        r=row(3)
        mem.step(r,slot);streamed.step(r,slot);store.flush(streamed.clock.now_us)
        # Grants ending exactly now have not settled yet and must remain live.
        assert all(r['settled'] or i in streamed.grants.pending for i,r in enumerate(streamed.grants))
    mem.finish();streamed.finish();store.flush(streamed.clock.now_us)
    assert mem.summary()==streamed.summary()
    for name in ('decisions','grants','slots'):assert getattr(mem,name)==list(getattr(streamed,name))
    assert mem.packets.records==list(streamed.packets.records)
    assert mem.mac.cycles==list(streamed.mac.cycles)
    assert mem.g.link.records==list(streamed.g.link.records)
    assert mem.clock.ledger==list(streamed.clock.ledger)
    assert len(streamed.packets.records.pending)<=30
    assert store.peak_live<500
    store.seal(streamed.clock.now_us)


def test_historical_records_not_retained_in_memory(tmp_path):
    store=LedgerStore(tmp_path/'ledger.sqlite');journal=store.journal('history')
    for chunk in range(100):
        for i in range(100):journal.append(dict(id=chunk*100+i))
        store.flush(chunk)
        assert not journal.pending
    assert len(journal)==10000 and journal.peak_pending==100
    assert journal[9999]['id']==9999
    store.seal(100)
