import numpy as np
import pandas as pd
from .protocol import signed_read,write_json,file_hash,verify,observation_identity,progress

PAIRS=[('F-P','F','P'),('F-N','F','N'),('N-P','N','P'),('O-F','O','F'),('O-N','O','N')]


def intervals(matrix,draws=10000,seed=20261012):
    x=np.asarray(matrix,float)
    if x.shape!=(5,25) or not np.all(np.isfinite(x)):raise ValueError('complete finite 5-policy x 25-trace matrix required')
    rng=np.random.default_rng(seed);r=rng.integers(0,5,(draws,5));c=rng.integers(0,25,(draws,25))
    crossed=x[r[:,:,None],c[:,None,:]].mean(axis=(1,2));fixed=x.mean(1)[r].mean(1)
    return dict(mean=float(x.mean()),low95=float(np.quantile(crossed,.025)),high95=float(np.quantile(crossed,.975)),
                fixed_pool_low95=float(np.quantile(fixed,.025)),fixed_pool_high95=float(np.quantile(fixed,.975)))


def report(ctx):
    verify(ctx,True);root=ctx['root'];sig=ctx['prepared']['signature'];rows=[];artifacts={}
    seeds=ctx['config']['evaluation_seeds']
    for task in ctx['tasks']:
        if task['group'] in ('P','F'):
            policy=next(r for r in ctx['prepared']['reused_policies'] if r['group']==task['group'] and r['policy_seed']==task['policy_seed'])['checkpoint']
        else:
            training=signed_read(root/'training'/task['task_id']/'result.json',sig)
            policy=training['checkpoints'][-1]
        if policy['learning_step']!=30000 or file_hash(policy['path'])!=policy['file_sha256']:raise ValueError('report policy changed')
        run=signed_read(root/'evaluation'/task['task_id']/'result.json',sig)
        if run['task']!=task or run['episodes']!=25:raise ValueError('complete evaluation matrix required')
        from .protocol import verify_files
        verify_files(run['artifacts'])
        artifacts.update(run['artifacts'])
        for eseed in seeds:
            p=root/'evaluation'/task['task_id']/f'{task["task_id"]}_eval{eseed}.json'
            x=signed_read(p,sig)
            if (x['task']!=task or x['eval_seed']!=eseed or x['observation_hash']!=observation_identity(ctx,task['group'])
                or x['policy_sha256']!=policy['file_sha256']):raise ValueError('report input mismatch')
            row={k:v for k,v in x.items() if isinstance(v,(int,float,bool))}
            row.update(group=task['group'],policy_seed=task['policy_seed'],eval_seed=eseed,physical_hash=x['physical_hash'],
                       guidance_hash=x['guidance_hash'],policy_sha256=x['policy_sha256'])
            rows.append(row)
    data=pd.DataFrame(rows)
    if len(data)!=500 or data.duplicated(['group','policy_seed','eval_seed']).any():raise ValueError('500 unique episodes required')
    for _,d in data.groupby(['policy_seed','eval_seed']):
        if d.physical_hash.nunique()!=1 or d.guidance_hash.nunique()!=1:raise ValueError('unpaired evaluation traces')
    tables=root/'tables';tables.mkdir(parents=True,exist_ok=True)
    data.to_csv(tables/'episode_metrics.csv',index=False)
    numeric=data.select_dtypes(include=np.number).columns.difference(['policy_seed','eval_seed'])
    policy=data.groupby(['group','policy_seed'])[numeric].mean().reset_index()
    policy.to_csv(tables/'policy_metrics.csv',index=False)
    group=policy.groupby('group')[numeric].agg(['mean','std'])
    group.to_csv(tables/'group_summary.csv')
    contrasts=[];differences=[]
    for name,a,b in PAIRS:
        for metric in ['goodput_mbps','plr','pu_interference_rate','pu_active_interference_rate']:
            matrices={g:data[data.group==g].pivot(index='policy_seed',columns='eval_seed',values=metric).reindex(index=range(1,6),columns=seeds).to_numpy() for g in (a,b)}
            delta=matrices[a]-matrices[b]
            summary=intervals(delta,ctx['config']['bootstrap_draws'],ctx['config']['bootstrap_seed'])
            contrasts.append(dict(comparison=name,metric=metric,**summary,positive_policy_means=int((delta.mean(1)>0).sum()),n_policy_seeds=5,n_traces=25))
            for i,s in enumerate(range(1,6)):
                for j,es in enumerate(seeds):differences.append(dict(comparison=name,metric=metric,policy_seed=s,eval_seed=es,difference=float(delta[i,j])))
    effects=pd.DataFrame(contrasts);effects.to_csv(tables/'paired_effects.csv',index=False)
    pd.DataFrame(differences).to_csv(tables/'paired_episode_differences.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6.4,3.6));g=effects[effects.metric=='goodput_mbps'];y=g['mean'].to_numpy()
    ax.errorbar(range(5),y,yerr=np.vstack([y-g.low95,g.high95-y]),fmt='o',capsize=4,color='#4c78a8')
    ax.axhline(0,color='#777777',lw=.8);ax.set_xticks(range(5),g.comparison)
    ax.set_ylabel('Paired system goodput difference (Mbps)');ax.grid(axis='y',alpha=.15)
    fig.tight_layout();fr=root/'figures';fr.mkdir(exist_ok=True)
    for ext in ['pdf','png','svg']:fig.savefig(fr/f'dqi_utility_contrasts.{ext}',dpi=220)
    plt.close(fig)
    lines=['# P/F/N/O阶段一诊断结果','',
        '20个策略在共同25条新物理trace上评价，500 episodes。均使用固定30k最终策略。',
        '区间重采样5个策略种子行和25条评价trace列，保留组间配对；未作多重比较校正。O使用未来目标，仅作诊断。','',
        '|比较|goodput差值 Mbps|95%区间|正差值策略种子|','|---|---:|---|---:|']
    for r in g.itertuples():lines.append(f'|{r.comparison}|{r.mean:.4f}|[{r.low95:.4f},{r.high95:.4f}]|{r.positive_policy_means}/5|')
    lines+=['','PLR、PU分母、逐模式服务/功率及每VT指标见原始case和tables。',
            'F−N针对新鲜度调整后的DQI数值整体；N−P针对元信息及其表示；O−F还可能包含N15预训练到N10目标集合的迁移差距。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    verify(ctx)
    write_json(root/'analysis_manifest.json',dict(signature=sig,input_files=artifacts,
        outputs={str(p):file_hash(p) for folder in (tables,fr) for p in folder.iterdir() if p.is_file()},
        method='crossed bootstrap + supplementary fixed-pool seed bootstrap',multiplicity_adjusted=False))
    progress(ctx,'report','completed',episodes=500);return dict(episodes=500,report=str(root/'report.md'))
