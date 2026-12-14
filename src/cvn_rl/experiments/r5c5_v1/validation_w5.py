"""Real pilot policies across S00-S06 and all N/M profiling architectures."""
import gc
import torch
from . import protocol
from .validation_w4 import parent_root,load_occupancy
from .validation_w3 import load_dqi
from .predictors import parameter_hash
from .runner import task
from .data import _inside


def check(value,*,dqi_root,occupancy_root,resume=False):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1,user_api='blas'):
        return _check(value,dqi_root=dqi_root,occupancy_root=occupancy_root,resume=resume)


def _check(value,*,dqi_root,occupancy_root,resume=False):
    if value['entry']['execution_scope']!='pilot':raise ValueError('W5 pilot root required')
    root=protocol.output_root(value['entry'])
    parents=[parent_root(p) for p in (dqi_root,occupancy_root)]
    index=protocol.read_json(parents[0]/'models/pilot/model_index.json')
    extra=set()
    for item in index['models'].values():
        meta=protocol.read_json(_inside(parents[0]/item['attempt'],parents[0])/'model_meta.json')
        dataset=(protocol.ROOT/meta['source_dataset']).resolve()
        bases=[p for p in dataset.parents if p.parent==protocol.ROOT/'tmp' and p.name.startswith('r5c5_preflight_v1')]
        if len(bases)!=1:raise ValueError('DQI data provenance namespace mismatch')
        extra.add(parent_root(bases[0]))
    guarded_parents=list(dict.fromkeys(parents+sorted(extra)))
    guarded={p:protocol.file_hash(p) for parent in guarded_parents for p in parent.rglob('*') if p.is_file()}
    # Single-process pilot proxy. W6 isolates server/training/local thread scopes.
    torch.set_num_threads(1)
    occupancy=load_occupancy(occupancy_root,value['entry'],value['devices']['server'])
    occupancy_hash=parameter_hash(occupancy.model)
    cases=protocol.conditions(value['entry'])
    for row in protocol.profile_cases(value['entry'])[1:6]:
        cases.append(dict(condition_id=row['profiling_id'],num_vehicles=row['num_vehicles'],num_channels=row['num_channels'],
                          regime=row['regime'],delivery='ideal',mac='priority_winner',input_branch='stress',stack_delay_us=0))
    results=[]
    for case in cases:
        dqi=load_dqi(parents[0],value['entry'],case['num_channels'],value['devices']['server'])
        old_hash=parameter_hash(dqi.model)
        for name in protocol.AGENTS:
            results.append(task(value,case,name,dqi,occupancy,resume=resume,
                                with_eval=case['condition_id'].startswith('S') or case['condition_id']=='P05'))
            protocol.write_json(root/'w5_progress.json',dict(level='W5_pilot_only',completed=len(results),total=24,
                preflight_passed=False,research_evidence=False,latest=case['condition_id']+'_'+name),root)
            gc.collect()
        assert parameter_hash(dqi.model)==old_hash
        del dqi;gc.collect()
    assert len(results)==24 and parameter_hash(occupancy.model)==occupancy_hash
    assert all(protocol.file_hash(p)==sha for p,sha in guarded.items())
    protocol.verify_protected(value['protected_hashes'])
    report=dict(level='W5_only',w5_checks_passed=True,protocol_hash=value['protocol_hash'],
        preflight_passed=False,research_evidence=False,pilot_actor_count=24,eval_episode_count=16,
        model_parent_files_verified=len(guarded),results=results,
        limitations=['1000-slot pilots do not establish convergence or RL performance',
            '300us local and W3 server durations are diagnostic constants, not measured inference budgets',
            'Pilot uses one host process with torch threads=1; W6 must isolate formal 4/1 thread scopes',
            'Streamed historical ledgers do not artificially bound genuine control FIFO overload',
            'Resume restarts interrupted tasks from seed; it is not exact slot/optimizer continuation'])
    protocol.write_json(root/'w5_validation.json',report,root)
    return report
