"""Actual short learning/evaluation, strict legacy replay and release receipt."""
import json
import subprocess
import sys
import time
import numpy as np
import torch
import psutil

from .protocol import ROOT, DOC, NEW, save, load, write, sha, verify, progress
from .data import Data, prefix
from .controllers import Controller, checkpoint, restore
from .lifecycle import collect, evaluate
from .dyna import MobilityCodec
from .engine import old_episode, tasks, import_reused


def run(ctx):
    if not ctx['preflight']: raise AssertionError('preflight namespace required')
    started=time.perf_counter(); verify(ctx['protected']); verify(ctx['sources'])
    progress(ctx,'preflight_tests')
    result=subprocess.run([sys.executable,'-m','pytest','tests/test_mobility_v3.py','-q','-p','no:cacheprovider',
        '--basetemp',str(ctx['root']/'pytest')],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (ctx['root']/'pytest.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    print(result.stdout,flush=True)
    if result.returncode: raise RuntimeError('interface tests failed; see pytest.log')
    data=Data(ctx); codec=MobilityCodec(); parity_count=0
    import_reused(ctx)
    for t in tasks():
        if t['reused']:
            row=load(ctx,ctx['root']/'episodes'/f'{t["id"]}.json')
            assert row['source_sha256']==sha(row['source_file'])
    def parity(obs,infos):
        nonlocal parity_count
        actual=np.stack([i['action_mask'] for i in infos])
        rebuilt=codec.masks_from_units(codec.units(obs),actual[:,1::2])
        np.testing.assert_array_equal(rebuilt,actual)
        encoded=codec.encode(obs)
        assert encoded.shape==(10,77) and np.isfinite(encoded).all()
        assert np.linalg.norm(encoded,axis=1).max()<=1+1e-12
        parity_count+=len(actual)*21
    cases={}
    for speed in [30,60,120]:
        progress(ctx,'preflight_generate',speed=speed,seed=2026101401)
        case=data.evaluation(speed,2026101401);cases[speed]=case
        b,tr,_=case
        np.testing.assert_allclose(np.linalg.norm(b.arrays['velocity_m_s'],axis=-1),speed/3.6)
        t=np.arange(5500)[:,None]
        assert np.all(tr.theta_input_cutoff_slot<t)
        assert np.all(tr.dqi_input_cutoff_slot<t)
        assert np.isfinite(tr.fresh_dqi).all() and np.isfinite(tr.power_cap).all()
        np.testing.assert_allclose(b.arrays['position_m'][-1,:,0]-b.arrays['position_m'][0,:,0],
                                   b.arrays['velocity_m_s'][0,:,0]*5.499,atol=1e-9)
    for v in [60,120]:
        for name in ['occupancy','arrivals','contention_priority']:
            np.testing.assert_array_equal(cases[30][0].arrays[name],cases[v][0].arrays[name])
        assert not np.array_equal(cases[30][0].arrays['gain_bs_true'],cases[v][0].arrays['gain_bs_true'])
    replays=[]
    for seed in [1,3,5]:
        c=Controller('proposed_esn_ddqn',seed,ctx['contract'],data)
        for speed in [60,120]:
            progress(ctx,'preflight_legacy_replay',seed=seed,speed=speed)
            old=json.loads(old_episode(speed,seed,860101).read_text(encoding='utf-8'))
            r=evaluate(data,c,data.legacy(speed,860101),callback=lambda n:progress(ctx,'preflight_replay_slot',seed=seed,speed=speed,slot=n),parity=parity)
            matched=0
            for key,v in old.items():
                if key in r and isinstance(v,(int,float)) and not isinstance(v,bool) and key!='wall_seconds':
                    np.testing.assert_allclose(r[key],v,rtol=1e-10,atol=1e-10);matched+=1
            for key in ['behavior_hashes','executed_action_hash','frozen_parameter_hash','physical_hash']:
                assert old[key]==r[key],f'legacy replay mismatch: {key}'
            assert matched>=80
            replays.append(dict(seed=seed,speed=speed,matched_numeric_fields=matched,source_sha256=sha(old_episode(speed,seed,860101))))
            save(ctx,ctx['root']/f'replays/ESN_p{seed}_v{speed}.json',r)
    short_esn=evaluate(data,c,prefix(*cases[30],1000),parity=parity)
    save(ctx,ctx['root']/'ESN30_short.json',short_esn)
    learner_rows=[]
    for method in NEW:
        progress(ctx,'preflight_learning',method=method)
        c=Controller(method,1,ctx['contract']);c.mode(False); initial=c.parameters_hash()
        env=data.env(*prefix(*data.training(894101),500));env.reset();c.reset()
        first=collect(c,env,500,parity=parity)
        assert first['terminal'] and c.parameters_hash()!=initial and c.updates()['q_updates']>0
        path=ctx['root']/f'checkpoints/{method}.pkl.gz'
        checkpoint(ctx,path,c)
        env2=data.env(*prefix(*data.training(894102),500));env2.reset();c.reset()
        second=collect(c,env2,500,parity=parity)
        expected=c.learning_hash()
        resumed,_=restore(ctx,path,resume=True)
        env3=data.env(*prefix(*data.training(894102),500));env3.reset();resumed.reset()
        replay=collect(resumed,env3,500,parity=parity)
        assert second['action_hash']==replay['action_hash'], 'resume action trajectory differs'
        assert resumed.learning_hash()==expected, 'resume learning state differs (timing excluded)'
        if c.is_dyna:
            fixed=c.policy.fixed_hash()
            env4=data.env(*prefix(*data.training(894103),1000));env4.reset();c.reset()
            nonterminal=collect(c,env4,500,parity=parity)
            assert not nonterminal['terminal'] and not c.policy.buffer
            assert np.any(c.policy.hq) and np.any(c.policy.he)
            terminal=collect(c,env4,500,parity=parity)
            assert terminal['terminal'] and not c.policy.buffer
            assert fixed==c.policy.fixed_hash() and c.policy.blocks==4
            assert c.policy.e_optimizer.t==8000 and c.policy.generated==2000000
        for speed in [30,60,120]:
            progress(ctx,'preflight_frozen_evaluation',method=method,speed=speed)
            r=evaluate(data,c,prefix(*cases[speed],1000),parity=parity)
            save(ctx,ctx['root']/f'evaluations/{method}_v{speed}.json',r)
        compact=ctx['root']/f'checkpoints/{method}_final.pkl.gz'
        checkpoint(ctx,compact,c,compact=True)
        inference,_=restore(ctx,compact)
        assert inference.parameters_hash()==c.parameters_hash()
        learner_rows.append(dict(method=method,steps_in_retained_controller=c.steps,
            actual_preflight_training_slots=2500 if c.is_dyna else 1500,updates=c.updates(),
            checkpoint_resume_equal=True,frozen_runtime_restored=True,parameter_hash=c.parameters_hash()))
    assert len(tasks())==900 and sum(t['reused'] for t in tasks())==150
    verify(ctx['protected']);verify(ctx['sources'])
    receipt=save(ctx,ctx['root']/'preflight.json',dict(passed=True,formal_signature=ctx['signature'],
        tests=result.stdout.strip(),runtime=ctx['runtime'],legacy_replays=replays,learners=learner_rows,
        mask_actions_checked=parity_count,physical_speeds_verified=[30,60,120],physical_seed=2026101401,
        reused_episode_imports_verified=150,full_checkpoint_roundtrip_exact=True,
        continuation_comparison='all learning/RNG/hidden/buffer fields, excluding only measured timing telemetry',
        actual_generated_physical_slots=16500,actual_training_joint_slots=5500,
        actual_frozen_evaluation_joint_slots=43000,protected_files_unchanged=len(ctx['protected']),
        sampled_rss_mib=psutil.Process().memory_info().rss/2**20,
        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        wall_seconds=time.perf_counter()-started,formal_training_started=False))
    path=ctx['root']/'preflight.json'
    write(ROOT/ctx['config']['release'],dict(passed=True,signature=ctx['signature'],
        receipt=path.relative_to(ROOT).as_posix(),receipt_sha256=sha(path),runtime=ctx['runtime']))
    progress(ctx,'preflight_passed',wall_seconds=receipt['wall_seconds'],formal_training_started=False)
    return receipt
