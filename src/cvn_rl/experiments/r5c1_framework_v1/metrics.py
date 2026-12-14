import numpy as np


def ratio(n,d):
    return float(n/d) if d else None


class Counters:
    def __init__(self, inventory):
        self.start=dict(inventory); self.end=dict(inventory); self.slots=0
        self.counts={k:0 for k in ['generated','dropped','completed','attempts','transmissions',
            'contention_lost','access_violation','pu_busy','pu_violation','positive_proposals','clips']}
        self.served=0.; self.proposal=0.; self.executed=0.
        self.legal_channel_total=0; self.position_exposure=np.zeros((10,10),np.int64)
        self.mode_transmissions={'A':0,'B':0}

    def add(self, event):
        self.slots+=1; self.end=dict(event['inventory']); self.served+=float(np.sum(event['served_bits']))
        fields={'generated':'generated','dropped':'dropped','completed':'completed','attempts':'attempted',
                'transmissions':'transmitted','contention_lost':'contention_lost','access_violation':'access_violation',
                'pu_busy':'busy','pu_violation':'pu_violation','positive_proposals':'positive_proposals','clips':'clip'}
        for k,v in fields.items():
            self.counts[k]+=int(np.sum(event[v]))
        self.proposal+=float(np.sum(event['proposal_mw'])); self.executed+=float(np.sum(event['executed_mw']))
        self.mode_transmissions[event['panel']]+=int(np.sum(event['transmitted']))
        self.legal_channel_total+=int(np.sum(event.get('legal_channels',0)))
        for v,position in enumerate(event.get('positions',[])):
            if position>=0:
                self.position_exposure[v,position]+=1

    def export(self):
        c=self.counts
        packet=self.start['packets']+c['generated']-c['dropped']-c['completed']-self.end['packets']
        bit=self.start['bits']+32000*(c['generated']-c['dropped'])-self.served-self.end['bits']
        scale=max(1,self.start['bits']+32000*c['generated'])
        if packet or abs(bit)>1e-6+1e-10*scale:
            raise ValueError(f'queue conservation failed: packets={packet}, bits={bit}')
        return {'slots':self.slots,'counts':dict(c),'served_bits':self.served,'queue_start':self.start,'queue_end':self.end,
                'proposal_mw_sum':self.proposal,'executed_mw_sum':self.executed,
                'legal_channel_total':self.legal_channel_total,'position_exposure':self.position_exposure.tolist(),
                'mode_transmissions':self.mode_transmissions,
                'goodput_mbps_per_VT':ratio(self.served,10*self.slots*.001*1e6),
                'overflow_PLR':ratio(c['dropped'],c['generated']),
                'PU_active_risk':ratio(c['pu_violation'],c['pu_busy']),
                'access_violation_per_tx':ratio(c['access_violation'],c['transmissions']),
                'CL_per_attempt':ratio(c['contention_lost'],c['attempts']),
                'UL_clip_per_positive_proposal':ratio(c['clips'],c['positive_proposals']),
                'packet_balance_error':packet,'bit_balance_error':bit}


def pool(episodes):
    if not episodes:
        raise ValueError('no episodes')
    counts={k:sum(e['counts'][k] for e in episodes) for k in episodes[0]['counts']}
    slots=sum(e['slots'] for e in episodes); served=sum(e['served_bits'] for e in episodes)
    return {'counts':counts,'slots':slots,'served_bits':served,
            'goodput_mbps_per_VT':ratio(served,10*slots*.001*1e6),
            'overflow_PLR':ratio(counts['dropped'],counts['generated']),
            'PU_active_risk':ratio(counts['pu_violation'],counts['pu_busy'])}


def independent_reduce(records, start):
    # Separate vectorized reduction, accepting execution fields rather than learner rewards.
    if not records:
        raise ValueError('empty independent reduction')
    fields={'generated':'generated','dropped':'dropped','completed':'completed','attempts':'attempted',
            'transmissions':'transmitted','contention_lost':'contention_lost','access_violation':'access_violation',
            'pu_busy':'busy','pu_violation':'pu_violation','positive_proposals':'positive_proposals','clips':'clip'}
    counts={name:int(np.asarray([r[field] for r in records],dtype=np.int64).sum()) for name,field in fields.items()}
    served=float(np.asarray([r['served_bits'] for r in records]).sum()); end=records[-1]['inventory']
    packet=start['packets']+counts['generated']-counts['dropped']-counts['completed']-end['packets']
    bit=start['bits']+32000*(counts['generated']-counts['dropped'])-served-end['bits']
    if packet or abs(bit)>1e-6+1e-10*max(1,start['bits']+32000*counts['generated']):
        raise ValueError('independent queue closure')
    return {'counts':counts,'served_bits':served,'goodput_mbps_per_VT':served/(10*len(records)*.001*1e6),
            'overflow_PLR':ratio(counts['dropped'],counts['generated']),
            'PU_active_risk':ratio(counts['pu_violation'],counts['pu_busy']),
            'packet_balance_error':packet,'bit_balance_error':bit}
