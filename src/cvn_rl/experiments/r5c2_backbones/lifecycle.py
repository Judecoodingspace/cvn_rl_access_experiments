from __future__ import annotations
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from .protocol import ROOT, read_json, file_hash, signed_read, signed_write, runtime, verify_original
from .inputs import verify_prepared, load_case, condition, DQI
from .engine import train_agent, save_checkpoint, load_checkpoint, evaluate_episode


def prefix(bundle, trace, slots):
    b = replace(bundle, arrays={k: v[:slots] for k, v in bundle.arrays.items()}, slots=slots, future_slots=0)
    fields = {k: v[:slots] for k, v in vars(trace).items() if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == bundle.slots}
    return b, replace(trace, **fields)


def validate(ctx, device, progress=None, resume=False):
    verify_prepared(ctx)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    result = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_r5c2_first_round_backbones.py', '-q',
                            '-p', 'no:cacheprovider', '--basetemp', str(ROOT/'tmp'/('first_backbone_tests_'+stamp))],
                            cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    print(result.stdout, flush=True); print(result.stderr, flush=True)
    log = ctx['root']/'validation_tests.log'; log.write_text(result.stdout+result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError('backbone lifecycle tests failed')
    torch.set_num_threads(ctx['config']['torch_threads'])
    # Compare memoized freshness variants against the unchanged original implementation.
    core = next(r for r in ctx['cores'] if r['id']=='eval_s1_e0')
    direct_cases = []
    pre = read_json(ctx['source']/'data/preprocessing.json')
    m = ctx['models']['T00']; predictor = FrozenDQIV2(m['model_path'], m['identity'], pre, device)
    for cid in ['C11','C13','C15','C18']:
        b, tr, _ = load_case(ctx, cid, core); direct = b.trace(); c = condition(ctx, cid)
        fill_dqi(b, direct, predictor, 10 if c['group']=='main' else 500, c, ctx['first']['entry'])
        for key in DQI:
            np.testing.assert_array_equal(getattr(direct, key), getattr(tr, key))
        direct_cases.append(cid)
    # Read-only numerical compatibility checks of two existing policies, not new formal results.
    checks = []
    for cid in ['B00','C00']:
        if progress: progress.update(phase='original ESN compatibility replay', current=cid+'_s1')
        b, tr, _ = load_case(ctx, cid, core)
        payload = torch.load(ctx['source']/f'rl_runs/{cid}_s1/policy.pt', map_location=device, weights_only=False)
        agent = create_shared_agent('proposed_esn_ddqn', 10, 10, 1, ctx['first']['entry']['agent_settings'])
        agent.device = torch.device(device); agent._ensure_initialized(np.zeros((10,77)))
        np.testing.assert_array_equal(agent.win, payload['win']); np.testing.assert_array_equal(agent.wres, payload['wres'])
        agent.q_net.load_state_dict(payload['q_state']); agent.target_net.load_state_dict(payload['target_state']); agent.gradient_updates=0
        task = {'id': 'ESN_'+cid+'_s1_compatibility', 'backbone': 'proposed_esn_ddqn', 'seed': 1, 'condition_id': cid, 'target_id': 'T00'}
        score, _ = evaluate_episode(ctx, agent, task, b, tr, 500, 5000, 0, progress)
        old = read_json(ctx['source']/f'rl_runs/{cid}_s1/result.json')['episodes'][0]
        for key, value in old.items():
            np.testing.assert_allclose(score[key], value, rtol=1e-8, atol=1e-8, err_msg=key)
        checks.append({'condition':cid, 'seed':1, 'episode':0, 'all_original_metrics_match':True,
                       'source_result_sha256':file_hash(ctx['source']/f'rl_runs/{cid}_s1/result.json')})
    return signed_write(ctx['root']/'validation.json', {'signature':ctx['signature'], 'passed':True,
                        'tests_exit_code':0, 'test_log_sha256':file_hash(log), 'direct_freshness_cases':direct_cases,
                        'original_policy_compatibility':checks, 'new_formal_RL':0, 'original_files_unchanged':verify_original(ctx)['passed']})


def pilot(ctx, device, progress=None, resume=False):
    verify_prepared(ctx)
    gate = ctx['root']/'pilot.json'
    if gate.exists() and resume:
        old = signed_read(gate, ctx['signature'])
        for rel, h in old['files'].items():
            if file_hash(ctx['root']/rel) != h: raise ValueError('pilot artifact changed')
        return old
    if gate.exists(): raise FileExistsError('pilot exists; use Resume')
    cfg = ctx['config']['pilot']; rows=[]; overall=time.perf_counter()
    for backbone in ctx['config']['backbones']:
        for cid in cfg['conditions']:
            task = {**next(t for t in ctx['tasks'] if t['backbone']==backbone and t['condition_id']==cid and t['seed']==cfg['seed']), 'pilot':True}
            folder = ctx['root']/'pilot_runs'/task['id']; folder.mkdir(parents=True,exist_ok=True)
            if progress: progress.update(phase='pilot loading', current=task['id'], completed_pilot_policies=len(rows), total_pilot_policies=6)
            started = time.perf_counter()
            core = next(r for r in ctx['cores'] if r['id']==f"train_s{cfg['seed']}")
            b, tr, meta = load_case(ctx, cid, core); loading=time.perf_counter()-started
            agent, timing = train_agent(ctx, task, b, tr, cfg['train_slots'], device, progress)
            if timing['replay_size'] < 99000 or (backbone=='lstm_ddqn' and not timing['sequence_windows']):
                raise AssertionError('pilot did not reach real replay-capacity regime')
            started=time.perf_counter(); save_checkpoint(ctx,task,agent,folder)
            loaded=load_checkpoint(ctx,task,folder,device,cfg['train_slots']); checkpoint_io=time.perf_counter()-started
            pb, pt = prefix(b,tr,cfg['warmup_slots']+cfg['scored_slots'])
            started=time.perf_counter()
            score, arrays=evaluate_episode(ctx,loaded,task,pb,pt,cfg['warmup_slots'],cfg['scored_slots'],0,progress)
            evaluation=time.perf_counter()-started
            started=time.perf_counter(); np.savez_compressed(folder/'slot_profile.npz',**arrays); slot_io=time.perf_counter()-started
            early=sum(x['seconds'] for x in timing['timing_blocks'] if x['end_step']<=10000)
            late=sum(x['seconds'] for x in timing['timing_blocks'] if x['end_step']>10000)
            record={'signature':ctx['signature'],'task':task,**timing,'data_loading_seconds':loading,
                    'checkpoint_save_load_seconds':checkpoint_io,'pilot_evaluation_seconds':evaluation,
                    'slot_io_seconds':slot_io,'pilot_metrics':score,'forecast_30000_training_seconds':early+late*10,
                    'research_evidence':False,'evaluation_source':'first training core prefix; no formal held-out performance',
                    'formal_weights_reusable':False}
            signed_write(folder/'result.json',record); rows.append(record)
            del agent,loaded,b,tr,pb,pt,arrays
            print(f"pilot completed {task['id']} ({len(rows)}/6)",flush=True)
    training=evaluation=io=loading=0.
    for backbone in ctx['config']['backbones']:
        main=[r for r in rows if r['task']['backbone']==backbone and r['task']['condition_id'] in ['B00','C00']]
        stress=[r for r in rows if r['task']['backbone']==backbone and r['task']['condition_id']=='C14']
        for selected,count in [(main,75),(stress,25)]:
            mean=lambda key:float(np.mean([r[key] for r in selected]))
            training+=count*mean('forecast_30000_training_seconds')
            evaluation+=count*5*mean('pilot_evaluation_seconds')*5500/1500
            io+=count*(mean('checkpoint_save_load_seconds')+5*mean('slot_io_seconds')*5)
            loading+=count*mean('data_loading_seconds')*(1+5*5500/30000)
    total=training+evaluation+io+loading
    files={p.relative_to(ctx['root']).as_posix():file_hash(p) for p in (ctx['root']/'pilot_runs').rglob('*') if p.is_file()}
    result={'signature':ctx['signature'],'passed':True,'runtime':runtime(device,ctx['config']['torch_threads']),
            'policies':rows,'pilot_wall_seconds':time.perf_counter()-overall,'files':files,'research_evidence':False,
            'formal_test_performance_used_for_selection':False,'forecast_seconds':total,
            'forecast_breakdown_seconds':{'learning':training,'final_evaluation':evaluation,'checkpoint_slot_io':io,'input_loading':loading},
            'planning_range_hours':[total*.75/3600,total*1.5/3600],
            'forecast_note':'Fixed six seed1 pilot policies; capacity-full learning extrapolation and 1500-to-5500 eval scaling. Planning range is not CI.',
            'estimated_final_npz_bytes':int(sum((ctx['root']/'pilot_runs'/r['task']['id']/'slot_profile.npz').stat().st_size for r in rows)/6*5*1000)}
    return signed_write(gate,result)


def freeze(ctx,device,progress=None,resume=False):
    verify_prepared(ctx); gates={}
    for name in ['validation.json','pilot.json']:
        gate=signed_read(ctx['root']/name,ctx['signature'])
        if not gate['passed']: raise ValueError('failing preflight gate')
        gates[name]=file_hash(ctx['root']/name)
    pilot_record=signed_read(ctx['root']/'pilot.json',ctx['signature'])
    if pilot_record['runtime']!=runtime(device,ctx['config']['torch_threads']): raise ValueError('pilot runtime differs')
    for rel,h in pilot_record['files'].items():
        if file_hash(ctx['root']/rel)!=h: raise ValueError('pilot changed')
    target=ctx['root']/'science_frozen.json'
    if target.exists():
        old=signed_read(target,ctx['signature'])
        if not resume: raise FileExistsError('science freeze exists; use Resume')
        if old['runtime']!=pilot_record['runtime']: raise ValueError('frozen runtime differs')
        return old
    signed_write(ctx['root']/'task_manifest.json',{'signature':ctx['signature'],'tasks':ctx['tasks'],'policy_count':200,
                 'final_episodes':1000,'learning_slots':6000000,'final_scored_slots':5000000,
                 'final_warmup_slots':500000,'predictors_retrained':0,'original_ESN_retrained':0})
    for name in ['prepared.json','task_manifest.json']:
        gates[name]=file_hash(ctx['root']/name)
    return signed_write(target,{'signature':ctx['signature'],'passed':True,'gates':gates,'tasks':ctx['tasks'],
                         'runtime':pilot_record['runtime'],'sources':ctx['spec'],'research_evidence':True,
                         'formal_training_started':False,'forecast_seconds':pilot_record['forecast_seconds']})
