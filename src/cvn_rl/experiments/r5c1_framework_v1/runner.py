"""Read-only verification and explicitly gated preparation/formal execution."""
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
from collections import deque
from .protocol import ROOT, DOC, CONTRACT, PLAN, contract, read, sha, write, inside, tasks, runtime, digest, verify_config
from .sources import verify_existing, manifest, verify_manifest
from .predictors import T00, Guidance, load_shared
from .engine import Engine
from .evaluation import evaluate
from .checkpoint import save, load
from .cost import check_resources, storage_bound

CONFIG=ROOT/'configs/r5c1_framework_comparison_v1.json'


@contextmanager
def writer(root):
    root=inside(root); root.mkdir(parents=True,exist_ok=True)
    f=(root/'writer.lock').open('a+b')
    try:
        if os.name=='nt':
            import msvcrt
            f.seek(0); f.write(b'0'); f.flush(); f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
    finally:
        f.close()  # OS releases this lock on process termination as well.


def paths(technical=False):
    cfg=verify_config(CONFIG)
    return ROOT/cfg['technical_root' if technical else 'formal_root']


def prepared(root,formal=False):
    pu,pm=load_shared(root/'shared_models/PU',formal)
    mcp,mm=load_shared(root/'shared_models/MCP',formal)
    if pm['kind']!='PU' or mm['kind']!='MCP':
        raise ValueError('shared predictor folders have swapped identities')
    q=read(root/'shared_models/cqi.json')
    if q['kind']!='CQI' or q['contract_sha256']!=sha(CONTRACT) or not q['value']>0:
        raise ValueError('CQI identity')
    if formal and (q['stage']!='formal' or q['samples']!=15600000 or len(q['identity'])!=300):
        raise ValueError('formal train-only CQI pool required')
    if formal and {x['seed'] for x in q['identity']}!={s for task in tasks() for s in task['episodes']}:
        raise ValueError('CQI pool must cover exactly the registered training seeds')
    return pu,mcp,mm['scale'],q['value']


def build(row,root_seed,assets_root,formal=False):
    pu,mcp,scale,q=prepared(assets_root,formal)
    return Engine(row,root_seed,Guidance(row,T00() if row in ['A2','B2'] else None,pu,mcp,scale),q)


def prepare(technical=False):
    from .offline_training import fit
    from .data import cqi_scale
    root=paths(technical)
    with writer(root):
        verify_existing(); check_resources(root)
        for kind in ['PU','MCP']:
            folder=root/'shared_models'/kind
            if (folder/'meta.json').exists():
                load_shared(folder,formal=not technical)
            else:
                def progress(state):
                    resources=check_resources(root)
                    write(root/'preparation_status.json',dict(state,resources=resources))
                fit(kind,folder,technical,progress)
            check_resources(root)
        if not (root/'shared_models/cqi.json').exists():
            cqi_scale(root/'shared_models',technical)
        prepared(root,formal=not technical)
        identity={p.relative_to(root).as_posix():sha(p) for p in (root/'shared_models').rglob('*')
                  if p.is_file() and p.name!='prepared.json' and '.partial' not in p.name}
        write(root/'shared_models/prepared.json',{'stage':'technical' if technical else 'formal',
              'contract_sha256':sha(CONTRACT),'files':identity,'research_evidence':not technical})
    return {'prepared':True,'stage':'technical' if technical else 'formal'}


def asset_hashes(root):
    files={}
    for kind in ['PU','MCP']:
        for name in ['meta.json','model.pt']:
            p=root/'shared_models'/kind/name; files[p.relative_to(ROOT).as_posix()]=sha(p)
    p=root/'shared_models/cqi.json'; files[p.relative_to(ROOT).as_posix()]=sha(p)
    return files


def require_release(root):
    release=read(root/'protocol/release.json')
    if not release.get('released') or release.get('contract_sha256')!=sha(CONTRACT) or release.get('plan_sha256')!=sha(PLAN):
        raise ValueError('no matching adopted contract/release')
    if not all(release.get('gates',{}).get(g,False) for g in ['G0','G1','G2','G3','G4','G5']):
        raise ValueError('release gates incomplete')
    verify_manifest(release['sources']); verify_manifest(release['assets'])
    proof=read(root/'protocol/preflight_acceptance.json')
    if sha(root/'protocol/preflight_acceptance.json')!=release['preflight_sha256'] or not proof.get('passed'):
        raise ValueError('real preflight acceptance missing or changed')
    prepared(root,True)
    return release


def ensure_evaluation(engine,task_root,kind,seeds,score_slots,repeat):
    folder=task_root/kind/f's{engine.controlled}'; folder.mkdir(parents=True,exist_ok=True)
    identity=engine.policy_hash()
    for s in seeds:
        path=folder/f'{s}.json'
        if path.exists():
            old=read(path)
            if old['parent_hash']!=identity or old['contract_sha256']!=sha(CONTRACT):
                raise ValueError('existing evaluation has a different parent')
            continue
        result=evaluate(engine,s,score_slots)
        result.update(repeat=repeat,parent_hash=identity,contract_sha256=sha(CONTRACT),kind=kind)
        write(path,result)


def compact(engine):
    result=copy.deepcopy(engine); result.training=False
    for a in result.agents.members:
        if result.row=='A1':
            a.windows.clear(); a.history.clear()  # Keep the online optimizer and trained weights.
        elif result.row=='B1':
            a.raw.clear(); a.replay.clear()
            a.actor_optimizer=None; a.critic_optimizer=None; a.har_optimizer=None
        else:
            a.core.replay.data.clear(); a.core.optimizer=None
    return result


def train():
    root=paths(); release=require_release(root)
    with writer(root):
        check_resources(root); sources=release['sources']; active=root/'active'
        for task in tasks():
            folder=root/'tasks'/task['row']/f"r{task['repeat']}"
            completed=folder/'complete.json'
            if completed.exists():
                meta=read(completed)
                if meta['contract_sha256']!=sha(CONTRACT):
                    raise ValueError('completed task contract differs')
                missing=[rel for rel in meta['outputs'] if not (ROOT/rel).is_file()]
                if missing:
                    complete_missing_evaluations(root,task)
                else:
                    verify_manifest(meta['outputs'])
                continue
            state=active/'commit.json'
            if state.exists():
                engine,meta=load(active)
                if (engine.row,engine.agents.root)!=(task['row'],task['root_seed']):
                    raise ValueError('active checkpoint belongs to another task')
                sequence=meta['sequence']
                write(folder/'training_ledger'/meta['ledger'],read(active/meta['ledger']))
            else:
                engine=build(task['row'],task['root_seed'],root,True); sequence=0
                engine.start(task['episodes'][0]); sequence+=1
                commit=save(active,engine,sequence,sources)
                write(folder/'training_ledger'/commit['ledger'],read(active/commit['ledger']))
            if engine.controlled==0 and engine.t==0:
                ensure_evaluation(engine,folder,'validation',contract()['seeds']['validation'],1500,task['repeat'])
            while engine.controlled<300000 or engine.har_remaining:
                if engine.har_remaining:
                    engine.drain_har(100); sequence+=1; commit=save(active,engine,sequence,sources)
                    write(folder/'training_ledger'/commit['ledger'],read(active/commit['ledger']))
                    check_resources(root); continue
                if engine.t==engine.slots:
                    if engine.controlled in [30000,100000,200000,250000,300000]:
                        ensure_evaluation(engine,folder,'validation',contract()['seeds']['validation'],1500,task['repeat'])
                    if engine.controlled==300000:
                        break
                    engine.start(task['episodes'][engine.controlled//5000])
                engine.step()
                if engine.training and engine.controlled and (engine.controlled%500==0 or engine.t==engine.slots):
                    # Passive slots do not create repeated controlled-clock commits.
                    if engine.t>engine.passive:
                        sequence+=1; commit=save(active,engine,sequence,sources)
                        write(folder/'training_ledger'/commit['ledger'],read(active/commit['ledger']))
                        check_resources(root)
                if engine.t==engine.slots or (engine.t>engine.passive and engine.controlled%100==0):
                    write(root/'status.json',{'row':task['row'],'repeat':task['repeat'],'controlled':engine.controlled,
                          'local_t':engine.t,'HAR_remaining':engine.har_remaining,'contract_sha256':sha(CONTRACT)})
            ensure_evaluation(engine,folder,'validation',contract()['seeds']['validation'],1500,task['repeat'])
            ensure_evaluation(engine,folder,'final',contract()['seeds']['final'],5000,task['repeat'])
            final=compact(engine); save(folder/'final_model',final,1,sources,resume_eligible=False)
            outputs={p.relative_to(ROOT).as_posix():sha(p) for p in folder.rglob('*') if p.is_file() and p.name!='complete.json'}
            write(completed,{'contract_sha256':sha(CONTRACT),'row':task['row'],'repeat':task['repeat'],
                            'controlled':engine.controlled,'outputs':outputs,'resume_eligible':False})
            # Reclaim only the active files referenced by our own committed manifest.
            latest=read(active/'commit.json'); (active/latest['payload']).unlink(); (active/'commit.json').unlink()
    return {'complete':True,'instances':20}


def complete_missing_evaluations(root,task):
    folder=root/'tasks'/task['row']/f"r{task['repeat']}"
    old=read(folder/'complete.json') if (folder/'complete.json').exists() else None
    if old:
        remaining={rel:h for rel,h in old['outputs'].items() if (ROOT/rel).is_file()}
        verify_manifest(remaining)
        missing=[rel for rel in old['outputs'] if not (ROOT/rel).is_file()]
        if any('/final/s300000/' not in rel and '/validation/s300000/' not in rel for rel in missing):
            raise ValueError('missing historical artifact needs restoration; never retrain or substitute final weights')
    engine,_=load(folder/'final_model',False)
    if engine.controlled!=300000:
        raise ValueError('final checkpoint is not the registered endpoint')
    ensure_evaluation(engine,folder,'final',contract()['seeds']['final'],5000,task['repeat'])
    ensure_evaluation(engine,folder,'validation',contract()['seeds']['validation'],1500,task['repeat'])
    if old:
        old['outputs']={p.relative_to(ROOT).as_posix():sha(p) for p in folder.rglob('*') if p.is_file() and p.name!='complete.json'}
        write(folder/'complete.json',old)


def evaluate_missing():
    root=paths(); require_release(root)
    with writer(root):
        for task in tasks():
            folder=root/'tasks'/task['row']/f"r{task['repeat']}"
            if (folder/'final_model/commit.json').exists():
                complete_missing_evaluations(root,task)
    return {'missing_evaluation_checked':True,'training_started_by_this_command':False}


def summarize(root):
    from .reporting import summarize as aggregate,stability
    records=[]; stable=[]
    for task in tasks():
        folder=root/'tasks'/task['row']/f"r{task['repeat']}"
        meta=read(folder/'complete.json'); verify_manifest(meta['outputs'])
        records.extend(read(p) for p in (folder/'final/s300000').glob('*.json'))
        points={s:[read(p)['score'] for p in (folder/'validation'/f's{s}').glob('*.json')] for s in [200000,250000,300000]}
        result=stability(points); result.update(row=task['row'],repeat=task['repeat']); stable.append(result)
    output=aggregate(records); output['validation_stability']=stable
    write(root/'reports/final_summary.json',output)
    return output


def status():
    root=paths(); complete=[p.relative_to(root).as_posix() for p in root.glob('tasks/*/r*/complete.json')]
    return {'planned_instances':20,'completed_instances':len(complete),'complete_files':complete,
            'active':read(root/'status.json') if (root/'status.json').exists() else None,
            'release_exists':(root/'protocol/release.json').exists(),'formal_training_started':bool(complete or (root/'active/commit.json').exists())}


def cli(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['verify','status','prepare','preflight','train','evaluate-missing','summarize'])
    parser.add_argument('--technical',action='store_true')
    args=parser.parse_args(argv); runtime()
    if args.action=='verify':
        verify_config(CONFIG)
        out={'existing':verify_existing(),'implementation_sources':len(manifest()),'storage_bound':storage_bound(),
             'scientific_preflight_passed':False,'formal_release':False}
    elif args.action=='status':
        out=status()
    elif args.action=='prepare':
        out=prepare(args.technical)
    elif args.action=='preflight':
        from .preflight import run
        out=run()
    elif args.action in ['train','evaluate-missing']:
        if args.technical:
            raise ValueError('formal train command cannot use technical assets')
        out=train() if args.action=='train' else evaluate_missing()
    else:
        out=summarize(paths())
    print(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
