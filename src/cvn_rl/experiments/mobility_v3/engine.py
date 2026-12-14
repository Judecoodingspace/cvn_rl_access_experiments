"""Sequential resumable formal tasks; preflight never calls run()."""
import time
from .protocol import ROOT, METHODS, NEW, read, save, load, sha, progress, verify, require_release
from .data import Data
from .controllers import Controller, restore
from .lifecycle import train, evaluate


def tasks():
    return [dict(method=m,speed_kmh=v,policy_seed=p,evaluation_seed=e,
            id=f'{m}_v{v}_p{p}_e{e}',reused=m==METHODS[0] and v in [60,120])
        for m in METHODS for v in [30,60,120] for p in [1,3,5] for e in range(860101,860126)]


def old_episode(speed,seed,trace):
    name='vt_pu_current_figures_v1' if speed==60 else 'vt_pu_reference120_extension_v1'
    return ROOT/f'results/revision_round2/r2_r02c01_r05c03_{name}/full25/episodes/reference_{speed}_x1_e{trace}_p{seed}.json'


def import_reused(ctx):
    for t in tasks():
        if not t['reused']: continue
        dest=ctx['root']/'episodes'/f'{t["id"]}.json'
        if dest.exists(): load(ctx,dest); continue
        src=old_episode(t['speed_kmh'],t['policy_seed'],t['evaluation_seed'])
        raw=read(src)
        save(ctx,dest,{**raw,'task':t,'source_task':raw['task'],'source_file':str(src),
            'source_sha256':sha(src),'source_signature':raw['signature'],'source_content_hash':raw['content_hash'],
            'origin':'reused_ESN_reference','independent_confirmation':False})


def run(ctx):
    if ctx['preflight']: raise AssertionError('formal run in preflight namespace')
    require_release(ctx); verify(ctx['protected']); verify(ctx['sources'])
    identity=ctx['root']/'run_identity.json'
    if identity.exists(): load(ctx,identity)
    else: save(ctx,identity,dict(contract=ctx['contract'],sources=ctx['sources'],runtime=ctx['runtime']))
    all_tasks=tasks(); data=Data(ctx); start=time.perf_counter()
    import_reused(ctx)
    for seed in range(860101,860126):
        progress(ctx,'prepare_speed30',trace=seed)
        data.evaluation(30,seed)
    for method in METHODS:
        for seed in [1,3,5]:
            if method in NEW:
                train(ctx,data,method,seed)
                c,_=restore(ctx,ctx['root']/f'training/{method}_p{seed}/final.pkl.gz')
                if (c.method,c.seed,c.steps)!=(method,seed,30000): raise AssertionError('final policy identity')
            else: c=Controller(method,seed,ctx['contract'],data)
            for t in all_tasks:
                if t['method']!=method or t['policy_seed']!=seed or t['reused']: continue
                dest=ctx['root']/'episodes'/f'{t["id"]}.json'
                if dest.exists(): load(ctx,dest); continue
                case=data.evaluation(t['speed_kmh'],t['evaluation_seed'])
                def callback(slot):
                    progress(ctx,'evaluation',task=t,slot=slot,total_slots=5500,
                        completed_episodes=len(list((ctx['root']/'episodes').glob('*.json'))),total_episodes=900)
                result=evaluate(data,c,case,callback=callback)
                save(ctx,dest,{**result,'task':t,'origin':'new_frozen_evaluation'})
            del c
    from .reporting import report
    output=report(ctx)
    verify(ctx['protected']); verify(ctx['sources'])
    result=save(ctx,ctx['root']/'completion.json',dict(passed=True,episodes=900,new_episodes=750,reused_episodes=150,
        new_training_collections=9,report=output,wall_seconds_this_invocation=time.perf_counter()-start,
        protected_files_unchanged=len(ctx['protected'])))
    progress(ctx,'complete',completed_episodes=900,total_episodes=900,new_training_collections=9)
    return result
