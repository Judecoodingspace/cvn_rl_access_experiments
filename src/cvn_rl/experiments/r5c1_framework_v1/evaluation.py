import copy
from .engine import Engine


def evaluate(parent,physical_seed,score_slots=5000):
    before=parent.training_hash()
    clone=Engine.__new__(Engine)
    clone.__dict__.update(parent.__dict__)
    clone.agents=parent.agents.evaluation_clone(physical_seed,parent.controlled)
    clone.guide=copy.deepcopy(parent.guide); clone.training=False; clone.costs={}; clone.signal_requirements={}
    clone.har_remaining=0; clone.har_target=0; clone.env=None
    clone.start(physical_seed,500+score_slots,200,500,'evaluation')
    q_before=[{k:v.copy() for k,v in a.table.items()} for a in clone.agents.members] if parent.row=='A1' else None
    result=clone.run()
    if parent.training_hash()!=before:
        raise AssertionError('evaluation mutated training state')
    if parent.row=='A1':
        from .protocol import tree_hash
        if tree_hash(q_before)!=tree_hash([a.table for a in clone.agents.members]):
            raise AssertionError('Induced evaluation changed Q')
    return {'seed':physical_seed,'checkpoint':parent.controlled,'row':parent.row,
            'physical_hash':clone.physical_hash,'score':result,'costs':clone.costs,
            'signal_requirements':clone.signal_requirements,
            'online_updates':sum(a.online_updates for a in clone.agents.members)-sum(a.online_updates for a in parent.agents.members) if parent.row=='A1' else 0}
