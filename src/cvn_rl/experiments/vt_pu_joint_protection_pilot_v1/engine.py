"""Four-way frozen-policy protection experiment: 18 reused plus 54 new records."""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd

from cvn_rl.experiments.vt_pu_contention_pilot_v1 import engine as parent
from cvn_rl.experiments.vt_pu_power_mask_pilot_v1.environment import fixed_bundle_hash, fixed_trace_hash
from cvn_rl.experiments.vt_pu_robustness_v1 import protocol as original
from cvn_rl.experiments.vt_pu_robustness_v1.policies import load_policy, state_hash
from cvn_rl.experiments.vt_pu_robustness_v1.execution import runtime_metadata
from cvn_rl.simulation.revision_physics_spec import array_hash, digest, file_hash, read_json, write_json
from .calibration import calibrate
from .protection import VARIANTS, calibrated_bundle
from .environment import make_env, trace_with_cap, ProtectionMetrics

ROOT=original.ROOT;DOC=original.DOC
CONFIG=ROOT/'configs/r2_r02c01_r05c03_vt_pu_joint_protection_pilot_v1.json'
CONTRACT=DOC/'design/joint_protection_pilot_contract_20261015.md'
REVIEW_METRICS=['mean_margin','min_margin','max_margin','mean_ul_selected_margin',
    'reviewed_ol_candidate_retention','reports_per_review_channel','selected_ol_mean_busy_posterior','reviewed_channel_busy_rate']
METRICS=list(dict.fromkeys(parent.METRICS+REVIEW_METRICS+['overlay_access_rate','underlay_interference_rate',
    'underlay_transmissions','overlay_transmissions','worst_vehicle_plr']))


def tasks(c):
    return [dict(task_id=f'{v}_{cid}_eval{e}_policy{p}',variant_id=v,condition_id=cid,evaluation_seed=e,policy_seed=p)
            for cid in c['condition_ids'] for e in c['evaluation_seeds'] for v in c['variants'] for p in c['policy_seeds']]


def context():
    c=read_json(CONFIG)
    if (c['version']!='vt_pu_joint_protection_pilot_v1' or c['variants']!=VARIANTS
        or c['policy_seeds']!=[1,3,5] or c['evaluation_seeds']!=[860101,860113,860125]
        or c['condition_ids']!=['reference_60','joint_margin_2']
        or c['calibration_fit_seeds']!=list(range(893101,893107))
        or c['calibration_check_seeds']!=list(range(893201,893204))
        or (c['warmup_slots'],c['scored_slots'],c['power_floor'],c['overlay_theta_min'],c['baseline_margin'],
            c['coordination_overhead_ms'],c['calibration_slots'],c['calibration_warmup_slots'],
            c['ul_gain_ratio_quantile'],c['ol_busy_posterior_max'])!=(500,5000,.2,.5,4,0,3000,500,.99,.005)
        or c['report_age_bin_edges_ms']!=[100,200]):
        raise ValueError('fixed four-way protection design differs')
    fit=set(c['calibration_fit_seeds']);hold=set(c['calibration_check_seeds'])
    if fit&hold or (fit|hold)&set(c['evaluation_seeds']):
        raise ValueError('fit/check/evaluation seeds overlap')
    upstream=parent.context()
    verification=parent.read(upstream,upstream['root']/'verification.json')
    frozen=parent.read(upstream,upstream['root']/'pilot_protocol_frozen.json')
    analysis=parent.read(upstream,upstream['root']/'analysis_manifest.json')
    if not verification['passed'] or verification['episodes']!=54:
        raise ValueError('verified contention pilot required')
    if (fit|hold)&set(upstream['base']['config']['evaluation_seeds']+upstream['base']['config']['pilot_seeds']):
        raise ValueError('calibration seed overlaps upstream evaluation')
    protected={**upstream['protected'],**upstream['sources'],**frozen['prepared_files'],**analysis['outputs']}
    for name in ['verification.json','pilot_protocol_frozen.json','analysis_manifest.json']:
        p=upstream['root']/name;protected[str(p)]=file_hash(p)
    for task in parent.tasks(upstream['config']):
        p=upstream['root']/'episodes'/f'{task["task_id"]}.json'
        parent.read(upstream,p);protected[str(p)]=file_hash(p)
    original.verify_files(protected)
    sources={str(p):file_hash(p) for p in [CONFIG,CONTRACT,ROOT/'scripts/vt_pu_joint_protection_pilot_v1.py',
        ROOT/'tests/test_vt_pu_joint_protection_pilot_v1.py',*sorted(Path(__file__).parent.glob('*.py'))]}
    root=(ROOT/c['output_root']).resolve()
    if root!=ROOT/'results/revision_round2/r2_r02c01_r05c03_vt_pu_joint_protection_pilot_v1':
        raise ValueError('isolated result root required')
    return dict(config=c,parent=upstream,base=upstream['base'],root=root,sources=sources,protected=protected,
        signature=digest(dict(config=c,parent_signature=upstream['signature'],sources=sources,protected_files=protected)))


def write(ctx,path,data):return original.signed_write(path,ctx,data)
def read(ctx,path):return original.signed_read(path,ctx)
def check(ctx):
    original.verify_files(ctx['sources']);original.verify_files(ctx['protected'])


def progress(ctx,status,completed=0,**fields):
    write_json(ctx['root']/'progress.json',dict(status=status,completed=completed,total=72,new_evaluation_total=54,
        signature=ctx['signature'],updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),**fields))


def load_calibration(ctx):
    frozen=read(ctx,ctx['root']/'calibration_frozen.json');original.verify_files(frozen['files'])
    p=frozen['parameters']
    if digest({k:v for k,v in p.items() if k!='parameter_hash'})!=p['parameter_hash']:
        raise ValueError('calibration parameter hash mismatch')
    return p


def freeze(ctx):
    marker=ctx['root']/'pilot_protocol_frozen.json'
    if marker.exists():
        frozen=read(ctx,marker);original.verify_files(frozen['prepared_files']);return frozen
    calibrate(ctx);parameters=load_calibration(ctx)
    cases=[]
    for cid in ctx['config']['condition_ids']:
        for seed in ctx['config']['evaluation_seeds']:
            b,tr=parent.case(ctx['parent'],cid,seed)
            cb,margins=calibrated_bundle(b,parameters)
            ctr=trace_with_cap(tr,cb)
            if fixed_bundle_hash(cb)!=fixed_bundle_hash(b) or fixed_trace_hash(ctr)!=fixed_trace_hash(tr):
                raise AssertionError('calibrated cap changed an unrelated input')
            cases.append(dict(condition_id=cid,evaluation_seed=seed,non_cap_physical_hash=fixed_bundle_hash(b),
                non_cap_trace_hash=fixed_trace_hash(tr),baseline_cap_hash=array_hash({'cap':b.arrays['cap_mw']}),
                calibrated_cap_hash=array_hash({'cap':cb.arrays['cap_mw']}),margin_min=float(margins.min()),
                margin_max=float(margins.max()),calibrated_spec_hash=cb.spec_hash))
    write(ctx,ctx['root']/'cases.json',dict(cases=cases))
    rows=tasks(ctx['config'])
    with (ctx['root']/'tasks.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    prepared={str(ctx['root']/n):file_hash(ctx['root']/n) for n in ['validation.json','calibration_frozen.json','cases.json','tasks.csv']}
    check(ctx)
    return write(ctx,marker,dict(task_count=72,new_evaluation_episodes=54,reused_baseline_episodes=18,training_tasks=0,
        config=ctx['config'],prepared_files=prepared,sources=ctx['sources'],protected_files=ctx['protected'],
        calibration_parameter_hash=parameters['parameter_hash'],parent_signature=ctx['parent']['signature'],
        independent_confirmation=False))


def evaluate_episode(ctx,agent,bundle,trace,variant,parameters,margins):
    started=time.perf_counter();warmup=500
    if bundle.slots!=5500 or agent.input_dim!=77:raise ValueError('complete frozen D episode required')
    env=make_env(ctx['base'],trace,bundle,variant,parameters,margins,warmup)
    obs,infos=env.reset();agent.reset_episode();agent.set_eval_mode(True)
    before=state_hash(agent);counter=ProtectionMetrics()
    hashes={k:hashlib.sha256() for k in ['actions','service','queue','reward','observations','masks']}
    executed=hashlib.sha256()
    for t in range(bundle.slots):
        if t==warmup:
            carry=sum(sum(p[1]<warmup for p in q) for q in env.queues)
            carry_bits=np.array([sum(p[0] for p in q if p[1]<warmup) for q in env.queues])
        backlog=np.array([bool(q) for q in env.queues]);actions=agent.select_actions(obs,infos)
        nxt,reward,_,record=env.step(actions)
        for k,value in dict(actions=actions,service=record['served_bits'],queue=record['queue_lengths'],reward=reward,
                            observations=obs,masks=np.stack([i['action_mask'] for i in infos])).items():
            hashes[k].update(np.ascontiguousarray(value).tobytes())
        executed.update(np.ascontiguousarray(record['executed_actions']).tobytes())
        if t>=warmup:counter.add(env,obs,infos,actions,reward,record,backlog)
        obs,infos=nxt,env.agent_infos()
    r=counter.metrics();carryout=sum(len(q) for q in env.queues)
    if r['generated_packets']+carry!=r['dropped_packets']+r['completed_packets']+carryout:
        raise AssertionError('scored packet ledger imbalance')
    pending=np.array([sum(p[0] for p in q) for q in env.queues]);v=counter.vehicle
    residual=v['arrivals']*32000+carry_bits-v['drops']*32000-v['served_bits']-pending
    np.testing.assert_allclose(residual,0,rtol=0,atol=1e-4)
    if state_hash(agent)!=before or agent.env_steps or len(agent.replay) or getattr(agent,'update_count',0):
        raise AssertionError('evaluation learned or changed parameters')
    r.update(carry_in_packets=carry,carry_out_packets=carryout,
        unfinished_scored_arrivals=r['generated_packets']-r['dropped_packets']-r['completed_scored_arrivals'],
        evaluation_parameters_frozen=True,frozen_parameter_hash=before,exploration_epsilon=0.,
        cqi_reference_mbps=ctx['base']['prepared']['references']['raw_link_q95'],dqi_reference_mbps=.7980265021324158,
        policy_input_cutoff='CQI=t-1; frozen DQI; P2 t-1; external mask review uses received current causal sensing reports',
        neural_training_tasks=0,wall_seconds=time.perf_counter()-started,
        packet_bit_ledger_max_abs_residual=float(np.abs(residual).max()),
        behavior_hashes={k:h.hexdigest() for k,h in hashes.items()},executed_action_hash=executed.hexdigest(),
        reused_baseline=False)
    return r


def reuse_baseline(ctx,task):
    path=ctx['parent']['root']/'episodes'/f'C_reassign_{task["condition_id"]}_eval{task["evaluation_seed"]}_policy{task["policy_seed"]}.json'
    old=parent.read(ctx['parent'],path)
    r={**old,'task':task,'reused_baseline':True,'source_episode_path':str(path),
        'source_episode_file_hash':file_hash(path),'source_content_hash':old['content_hash'],
        'source_signature':old['signature'],'source_task':old['task'],'source_evaluation_wall_seconds':old['wall_seconds'],
        'wall_seconds':0.,'mean_margin':4.,'min_margin':4.,'max_margin':4.,
        'mean_ul_selected_margin':4. if old['underlay_transmissions'] else None}
    for k in REVIEW_METRICS:
        r.setdefault(k,None)
    return r


def run(ctx):
    frozen=freeze(ctx);parameters=load_calibration(ctx)
    agents={p:load_policy(ctx['base'],p) for p in ctx['config']['policy_seeds']}
    done=new_done=reused=0;durations=[];current_key=None
    expected={(r['condition_id'],r['evaluation_seed']):r for r in read(ctx,ctx['root']/'cases.json')['cases']}
    for task in tasks(ctx['config']):
        path=ctx['root']/'episodes'/f'{task["task_id"]}.json'
        if path.exists():
            r=read(ctx,path)
            if r['task']!=task or not r['evaluation_parameters_frozen']:raise ValueError('incompatible completed task')
            done+=1;reused+=int(r['reused_baseline']);new_done+=int(not r['reused_baseline']);continue
        key=(task['condition_id'],task['evaluation_seed'])
        progress(ctx,'running',done,current=task['task_id'],new_evaluated=new_done,reused=reused,
                 eta_seconds=float(np.mean(durations))*(54-new_done) if durations else None)
        if task['variant_id']=='C0_baseline':
            r=reuse_baseline(ctx,task);reused+=1
        else:
            if key!=current_key:
                source,source_trace=parent.case(ctx['parent'],*key)
                adjusted,adjusted_margins=calibrated_bundle(source,parameters)
                current_key=key
            use_cal=task['variant_id'] in ['C2_ul_calibrated','C3_combined']
            b=adjusted if use_cal else source
            tr=trace_with_cap(source_trace,b) if use_cal else source_trace
            margins=adjusted_margins if use_cal else np.full(b.slots,4.)
            r=evaluate_episode(ctx,agents[task['policy_seed']],b,tr,task['variant_id'],parameters,margins)
            if (fixed_bundle_hash(b)!=expected[key]['non_cap_physical_hash'] or
                fixed_trace_hash(tr)!=expected[key]['non_cap_trace_hash']):
                raise AssertionError('shared non-cap array changed')
            cap_hash=expected[key]['calibrated_cap_hash' if use_cal else 'baseline_cap_hash']
            if array_hash({'cap':b.arrays['cap_mw']})!=cap_hash:raise AssertionError('frozen cap differs')
            durations.append(r['wall_seconds']);new_done+=1
        write(ctx,path,{**r,'task':task,'development_evidence':True,'independent_confirmation':False,
            'calibration_parameter_hash':parameters['parameter_hash'],'coordination_overhead_ms':0,
            'runtime':runtime_metadata(ctx['base'])})
        done+=1
        message=f'{done}/72 new={new_done}/54 reused={reused}/18 {task["task_id"]} {r["wall_seconds"]:.2f}s'
        print(message,flush=True)
        with (ctx['root']/'run.log').open('a',encoding='utf-8') as f:f.write(message+'\n')
    original.verify_files(frozen['prepared_files']);check(ctx)
    report(ctx);result=verify(ctx);progress(ctx,'completed',72,new_evaluated=54,reused=18)
    return result


def episode_frame(ctx):
    rows=[];vehicle_rows=[]
    for task in tasks(ctx['config']):
        r=read(ctx,ctx['root']/'episodes'/f'{task["task_id"]}.json')
        if r['task']!=task:raise ValueError('episode task mismatch')
        seconds=r['scored_slots']*.001
        r.update(underlay_goodput_mbps=r['underlay_served_bits']/seconds/1e6,
            overlay_goodput_mbps=r['overlay_served_bits']/seconds/1e6,
            low_power_ul_goodput_mbps=r['low_power_ul_served_bits']/seconds/1e6,
            contention_loss_fraction=r['contention_lost_count']/r['attempted_count'] if r['attempted_count'] else None,
            worst_vehicle_plr=max(x for x in r['per_vehicle_plr'] if x is not None))
        rows.append({**task,**{k:r[k] for k in METRICS},'reused_baseline':r['reused_baseline'],
            'evaluation_parameters_frozen':r['evaluation_parameters_frozen'],'zero_ul_active_exposure':r['ul_active_channel_slots']==0,
            'wall_seconds':r['wall_seconds'],'bit_residual':r['packet_bit_ledger_max_abs_residual']})
        for v in range(10):
            vehicle_rows.append({**task,'vehicle':v,'goodput_mbps':r['per_vehicle_goodput_mbps'][v],
                'plr':r['per_vehicle_plr'][v],**{k:values[v] for k,values in r['per_vehicle_counters'].items()}})
    return pd.DataFrame(rows),pd.DataFrame(vehicle_rows)


def report(ctx):
    df,vehicles=episode_frame(ctx);folder=ctx['root']/'tables';folder.mkdir(parents=True,exist_ok=True)
    df.to_csv(folder/'episode_metrics.csv',index=False);vehicles.to_csv(folder/'vehicle_metrics.csv',index=False)
    summary=df.groupby(['condition_id','variant_id'])[METRICS].agg(lambda x:x.mean(skipna=False)).reset_index()
    zero=df.groupby(['condition_id','variant_id']).zero_ul_active_exposure.sum()
    summary['zero_ul_active_exposure_episodes']=[int(zero.loc[(r.condition_id,r.variant_id)]) for _,r in summary.iterrows()]
    summary.to_csv(folder/'condition_summary.csv',index=False)
    df.groupby(['condition_id','variant_id','policy_seed'])[METRICS].agg(lambda x:x.mean(skipna=False)).to_csv(folder/'policy_seed_summary.csv')
    paired=[]
    for cid in ctx['config']['condition_ids']:
        for a,b in [('C1_ol_review','C0_baseline'),('C2_ul_calibrated','C0_baseline'),('C3_combined','C0_baseline'),
                    ('C3_combined','C1_ol_review'),('C3_combined','C2_ul_calibrated')]:
            x=df[(df.condition_id==cid)&(df.variant_id==a)].set_index(['policy_seed','evaluation_seed'])
            y=df[(df.condition_id==cid)&(df.variant_id==b)].set_index(['policy_seed','evaluation_seed'])
            for m in METRICS:
                d=x[m]-y[m]
                paired.append(dict(condition_id=cid,treatment=a,control=b,metric=m,paired_mean_delta=d.mean(skipna=False),
                    min_case_delta=d.min(skipna=False),max_case_delta=d.max(skipna=False),positive_cases=int((d>1e-10).sum()),
                    negative_cases=int((d < -1e-10).sum()),valid_cases=int(d.notna().sum()),paired_cases=len(d)))
    pd.DataFrame(paired).to_csv(folder/'paired_changes.csv',index=False)
    parameters=load_calibration(ctx)
    lines=['# OL复核与UL保护校准开发pilot','',
        '72个配对记录：18个C0引用上轮C、54个新评价；冻结D seeds1/3/5，开发trace860101/860113/860125，reference/joint。',
        '新增RL/神经训练0。独立拟合6条trace、另3条检查，每条生成两种情境；校准slot不计作RL评价episode。',
        'C0原C；C1仅OL报告融合；C2仅年龄分层UL cap；C3结合。四组均保持UL门槛.2、原OL θ>.5与私有感知门槛、原C协调。','',
        '| 情境 | 配置 | Goodput Mbps | PLR | PU访问违规 | PU活跃超限 | UL条件超限 | UL Goodput | UL发射 | 无UL暴露episode |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        risk='NA' if pd.isna(r.underlay_active_interference_rate) else f'{r.underlay_active_interference_rate*100:.3f}%'
        lines.append(f'| {r.condition_id} | {r.variant_id} | {r.goodput_mbps:.2f} | {r.plr*100:.2f}% | '
            f'{r.pu_access_rate*100:.3f}% | {r.pu_active_interference_rate*100:.3f}% | {risk} | '
            f'{r.underlay_goodput_mbps:.3f} | {r.underlay_transmissions:.1f} | {r.zero_ul_active_exposure_episodes} |')
    lines+=['',f'冻结年龄裕量：{parameters["age_margins"]}，年龄边界100/200ms；缺样本年龄用最大已拟合裕量。',
        f'独立拟合Pd={parameters["sensing_pd"]:.6f}、Pfa={parameters["sensing_pfa"]:.6f}；OL忙后验门槛.005。',
        'OL融合假设给定PU状态的本地感知条件独立；只从有队列且θ>.5的原OL masks解释报告。空队列、无可解释报告为未知。',
        'UL校准是候选增益比q99，不能自动视为最终所选UL的条件风险保证；年龄还与校准分布其他误差关联，不证明年龄因果作用。',
        '协调/报告零耗时、P2解析预测；不构成实际部署开销、完整MAC或正式神经模型证据。',
        '率按episode宏平均；任何NA保留，不用0替代；UL暴露和服务单独列出。',
        '每情境只有3个策略seed×3条已查看trace；独立校准检查不是独立最终确认。',
        '目标：访问≤1%、PLR约16.07%；完整性通过不代表两项目标同时满足。原论文与历史结果未覆盖。']
    path=ctx['root']/'report.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return write(ctx,ctx['root']/'analysis_manifest.json',dict(passed=True,records=72,new_evaluation_episodes=54,
        reused_baseline_episodes=18,training_tasks=0,independent_confirmation=False,
        outputs={str(p):file_hash(p) for p in [path,*sorted(folder.glob('*.csv'))]}))


def verify(ctx):
    frozen=read(ctx,ctx['root']/'pilot_protocol_frozen.json');original.verify_files(frozen['prepared_files'])
    analysis=read(ctx,ctx['root']/'analysis_manifest.json');original.verify_files(analysis['outputs']);load_calibration(ctx)
    df,_=episode_frame(ctx)
    if (len(df)!=72 or df.task_id.nunique()!=72 or int(df.reused_baseline.sum())!=18
        or not df.evaluation_parameters_frozen.all() or df.bit_residual.max()>1e-4):
        raise AssertionError('incomplete protected evaluation or ledger mismatch')
    for task in [t for t in tasks(ctx['config']) if t['variant_id']=='C0_baseline']:
        r=read(ctx,ctx['root']/'episodes'/f'{task["task_id"]}.json')
        old=parent.read(ctx['parent'],Path(r['source_episode_path']))
        if file_hash(r['source_episode_path'])!=r['source_episode_file_hash'] or old['content_hash']!=r['source_content_hash']:
            raise AssertionError('reused source differs')
        for k,v in old.items():
            if k not in {'signature','content_hash','task','wall_seconds','runtime'} and r[k]!=v:
                raise AssertionError(f'reused metric changed: {k}')
    expected=df.groupby(['condition_id','variant_id'])[METRICS].agg(lambda x:x.mean(skipna=False))
    observed=pd.read_csv(ctx['root']/'tables/condition_summary.csv').set_index(['condition_id','variant_id'])
    np.testing.assert_allclose(observed.loc[expected.index,METRICS],expected,rtol=1e-10,atol=1e-10,equal_nan=True)
    check(ctx)
    return write(ctx,ctx['root']/'verification.json',dict(passed=True,records=72,new_evaluation_episodes=54,
        reused_baseline_episodes=18,training_tasks=0,protected_files_unchanged=len(ctx['protected']),
        independent_confirmation=False,numerical_integrity_is_not_performance_success=True))
