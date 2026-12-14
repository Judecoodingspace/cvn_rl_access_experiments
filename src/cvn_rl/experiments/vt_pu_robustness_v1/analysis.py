from pathlib import Path
import numpy as np
import pandas as pd

from .protocol import task_rows, signed_read, signed_write, verify_dependencies
from .scenarios import world
from cvn_rl.simulation.revision_physics_spec import file_hash

MAIN = ['goodput_mbps', 'plr', 'pu_active_interference_rate', 'pu_interference_rate',
        'underlay_active_interference_rate']


def paired_statistics(matrix, reference, row_draws, column_draws):
    if not np.isfinite(matrix).all() or not np.isfinite(reference).all():
        return dict(mean=None, delta=None, ci95_fixed_pool=None, ci95_crossed=None,
                    finite_episode_count=int(np.isfinite(matrix).sum()),
                    note='zero-exposure NA present; conditional-risk comparisons not imputed')
    delta = matrix - reference
    fixed = delta.mean(1)[row_draws].mean(1)
    crossed = delta[row_draws[:, :, None], column_draws[:, None, :]].mean((1, 2))
    return dict(mean=float(matrix.mean()), delta=float(delta.mean()),
                ci95_fixed_pool=np.quantile(fixed, [.025, .975]).tolist(),
                ci95_crossed=np.quantile(crossed, [.025, .975]).tolist(),
                finite_episode_count=int(matrix.size))


def report(ctx):
    from .protocol import require_frozen
    require_frozen(ctx)
    rows=[]; inputs={}; samples=[]
    for task in task_rows(ctx['config']):
        path=ctx['root']/'episodes'/f'{task["task_id"]}.json'
        result=signed_read(path,ctx)
        if result['task']!=task or not result['evaluation_parameters_frozen']:
            raise ValueError('incomplete/mismatched formal episode')
        inputs[str(path)]=file_hash(path)
        row={k:v for k,v in result.items() if isinstance(v,(float,int,str)) or v is None}
        row.update(task);rows.append(row)
        for name, s in result['sample_distributions'].items():
            samples.append({**task,'distribution':name,**s})
    df=pd.DataFrame(rows); out=ctx['root']/'tables';out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/'episode_metrics.csv',index=False)
    pd.DataFrame(samples).to_csv(out/'episode_distributions.csv',index=False)
    seed_summary=df.groupby(['condition_id','policy_seed'])[MAIN].agg(lambda s:s.mean(skipna=False)).reset_index()
    seed_summary.to_csv(out/'seed_metrics.csv',index=False)
    rng=np.random.default_rng(20261011)
    rs=rng.integers(0,5,(10000,5)); cs=rng.integers(0,25,(10000,25))
    statistics=[]
    def matrix(name,metric):
        return df[df.condition_id==name].pivot(index='policy_seed',columns='evaluation_seed',
                values=metric).reindex(index=ctx['config']['policy_seeds'],
                columns=ctx['config']['evaluation_seeds']).to_numpy(dtype=float)
    for c in ctx['config']['conditions']:
        ref='reference_60' if c['speed_kmh']==60 else 'high120_reference'
        for metric in MAIN:
            statistics.append(dict(condition_id=c['condition_id'],metric=metric,reference=ref,
                              **paired_statistics(matrix(c['condition_id'],metric),matrix(ref,metric),rs,cs)))
    pd.DataFrame(statistics).to_csv(out/'paired_effects.csv',index=False)
    diagnostic_rows=[]
    for c in ctx['config']['conditions']:
        for seed in ctx['config']['evaluation_seeds']:
            meta=signed_read(ctx['root']/'formal/views'/c['condition_id']/f'eval{seed}'/'case.json',ctx)
            diagnostic_rows.append(dict(condition_id=c['condition_id'],evaluation_seed=seed,
                                  world=world(c),**meta['diagnostics']))
    pd.DataFrame(diagnostic_rows).to_csv(out/'trace_diagnostics.csv',index=False)
    _plots(ctx,df,rs,cs)
    group=df.groupby('condition_id')[MAIN].agg(lambda s:s.mean(skipna=False)).reindex([c['condition_id'] for c in ctx['config']['conditions']])
    lines=['# VT-PU frozen deployment evaluation', '',
           'D Full five fixed 30k policies; 25 common traces; no learning. All 19 conditions retained.',
           'Goodput is system Mbps; PLR is overflow/generated. PU-active interference uses active channel-slots.',
           'Underlay-active interference additionally conditions on actual UL transmission. NA is zero exposure.',
           'Intervals resample five policy rows; supplementary crossed intervals resample full trace columns.',
           'Policy seeds share one training pool. Intervals are exploratory, without multiplicity correction.', '',
           '| Condition | Goodput Mbps | PLR | PU-active interference | UL-active interference |',
           '|---|---:|---:|---:|---:|']
    for name,r in group.iterrows():
        def number(v):return f'{v:.6g}' if np.isfinite(v) else 'NA'
        lines.append('| '+name+' | '+' | '.join(number(r[k]) for k in
                     ['goodput_mbps','plr','pu_active_interference_rate','underlay_active_interference_rate'])+' |')
    lines += ['', 'Low violation must be read with UL transmissions, no-access, queues, power and goodput.',
              'No claim of zero-risk protection, universal robustness, GNSS calibration, or full 3GPP compliance.',
              'This pool becomes development data if used to select stage-two improvements.']
    (ctx['root']/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    evidence=['# Reviewer evidence map','',
              '| Requirement | Conditions | Output |','|---|---|---|',
              '| R2-C1 gain/position sensitivity | signed bias and position sigma | gain_position.png/pdf; paired_effects.csv |',
              '| R2-C1 actual gain vs estimate | all, margins and joint | trace_diagnostics.csv; episode_distributions.csv; raw counts |',
              '| R5-C3 shadow/fading/delay | single factors and joint | full episode/seed tables |',
              '| R5-C3 protection margins | reference/joint kappa1/2/4 | margin_tradeoff.png/pdf; exposure counts |',
              '| R5-C3 high mobility | high120 cases | same-speed paired effects; full tables |',
              '', 'Figures are new assets; no manuscript/old figure was modified. Scientific claims require result review and visual QA.']
    (ctx['root']/'response_evidence_map.md').write_text('\n'.join(evidence)+'\n',encoding='utf-8')
    files={str(p):file_hash(p) for folder in [out,ctx['root']/'figures'] for p in folder.glob('*') if p.is_file()}
    for name in ['report.md','response_evidence_map.md']:files[str(ctx['root']/name)]=file_hash(ctx['root']/name)
    verify_dependencies(ctx)
    return signed_write(ctx['root']/'analysis_manifest.json',ctx,dict(passed=True,episodes=2375,
                         inputs=inputs,outputs=files,statistics=statistics,visual_qa_completed=False))


def _plots(ctx,df,rs,cs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=ctx['root']/'figures';folder.mkdir(parents=True,exist_ok=True)
    metrics=['goodput_mbps','plr','pu_active_interference_rate']
    def points(ax,names,x,metric):
        means=[];low=[];high=[]
        for name in names:
            a=df[df.condition_id==name].pivot(index='policy_seed',columns='evaluation_seed',values=metric).to_numpy()
            v=a.mean(1);boot=v[rs].mean(1);bounds=np.quantile(boot,[.025,.975])
            means.append(v.mean());low.append(v.mean()-bounds[0]);high.append(bounds[1]-v.mean())
        ax.errorbar(x,means,yerr=np.array([low,high]),marker='o',capsize=3)
        ax.grid(alpha=.25);ax.set_ylabel(metric.replace('_',' '))
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    bias=['gain_bias_minus6_db','gain_bias_minus3_db','reference_60','gain_bias_plus3_db','gain_bias_plus6_db']
    pos=['reference_60','position_sigma_5_m','position_sigma_20_m']
    for j,m in enumerate(metrics):
        points(axes[0,j],bias,[-6,-3,0,3,6],m);axes[0,j].set_xlabel('Injected estimate bias (dB)')
        points(axes[1,j],pos,[0,5,20],m);axes[1,j].set_xlabel('Position SD per coordinate (m)')
    fig.suptitle('D Full frozen deployment: 5 policies x 25 common traces; 95% policy-row intervals')
    for suffix in ['pdf','png']:fig.savefig(folder/f'gain_position.{suffix}',dpi=250)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for j,m in enumerate(metrics):
        points(axes[j],['reference_margin_1','reference_60','reference_margin_4'],[1,2,4],m)
        points(axes[j],['joint_margin_1','joint_margin_2','joint_margin_4'],[1,2,4],m)
        axes[j].set_xlabel('Protection margin (linear)');axes[j].legend(['Reference','Joint'])
    for suffix in ['pdf','png']:fig.savefig(folder/f'margin_tradeoff.{suffix}',dpi=250)
    plt.close(fig)


def verify(ctx):
    from .protocol import require_frozen, verify_files
    require_frozen(ctx)
    manifest=signed_read(ctx['root']/'analysis_manifest.json',ctx)
    verify_files(manifest['inputs']);verify_files(manifest['outputs'])
    rows=task_rows(ctx['config'])
    for t in rows:
        r=signed_read(ctx['root']/'episodes'/f'{t["task_id"]}.json',ctx)
        if (r['task']!=t or r['scored_slots']!=5000 or r['channel_slots']!=50000
                or not r['evaluation_parameters_frozen']):
            raise ValueError('formal task identity/clock/frozen gate failed')
        if r['generated_packets']+r['carry_in_packets']!=r['dropped_packets']+r['completed_packets']+r['carry_out_packets']:
            raise ValueError('packet ledger failed')
    verify_dependencies(ctx)
    return signed_write(ctx['root']/'verification.json',ctx,dict(passed=True,episodes=len(rows),
                        training_tasks=0,visual_qa_completed=manifest['visual_qa_completed'],
                        scientific_robustness_conclusion='requires human result review; integrity is not a performance guarantee'))
