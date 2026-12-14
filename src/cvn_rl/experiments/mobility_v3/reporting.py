"""Complete-only scientific figure and paired whole-trace summaries."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .protocol import ROOT, METHODS, save, load, sha
from .engine import tasks

METRICS=['per_vt_goodput_mbps','plr','pu_active_interference_rate']
LABELS=['ESN-DDQN','DDQN','LSTM-DDQN','Dyna-ESN B']


def report(ctx):
    rows=[]
    for task in tasks():
        path=ctx['root']/'episodes'/f'{task["id"]}.json'
        if not path.exists(): raise ValueError('complete900 episodes required before paper plot')
        r=load(ctx,path)
        if r['task']!=task or not r['evaluation_parameters_frozen']: raise AssertionError('episode identity')
        if r['scored_slots']!=5000 or r['packet_bit_ledger_max_abs_residual']>1e-4: raise AssertionError('score/ledger')
        if r['generated_packets']+r['carry_in_packets']!=r['dropped_packets']+r['completed_packets']+r['carry_out_packets']:
            raise AssertionError('packet count ledger')
        expected=[r['served_bits']/5/1e7,
                  r['dropped_packets']/r['generated_packets'] if r['generated_packets'] else np.nan,
                  r['pu_interference_count']/r['busy_channel_slots'] if r['busy_channel_slots'] else np.nan]
        np.testing.assert_allclose([r[k] for k in METRICS],expected,rtol=1e-10,atol=1e-12)
        if r['pu_interference_count']!=r['ol_interference_count']+r['ul_interference_count']: raise AssertionError('interference ledger')
        row={**task,**{k:v for k,v in r.items() if isinstance(v,(str,int,float,bool)) or v is None}}
        row.update(task); rows.append(row)
    df=pd.DataFrame(rows)
    if len(df)!=900 or int(df.reused.sum())!=150: raise AssertionError('matrix incomplete')
    if (df.groupby(['method','policy_seed']).frozen_parameter_hash.nunique()!=1).any():
        raise AssertionError('policy weights differ across speeds/traces')
    if (df.groupby(['speed_kmh','evaluation_seed']).physical_hash.nunique()!=1).any():
        raise AssertionError('external physical cases differ across methods/policies')
    folder=ctx['root']/'tables';folder.mkdir(exist_ok=True)
    df.to_csv(folder/'episode_metrics.csv',index=False)
    per=df.groupby(['method','speed_kmh','policy_seed'])[METRICS].mean()
    per.to_csv(folder/'per_policy_metrics.csv')
    summary=per.groupby(['method','speed_kmh']).agg(['mean','std'])
    summary.to_csv(folder/'condition_summary.csv')
    risk=[]
    for (m,v),g in df.groupby(['method','speed_kmh']):
        den=int(g.ul_active_channel_slots.sum());num=int(g.ul_interference_count.sum())
        risk.append(dict(method=m,speed_kmh=v,UL_busy_exposure=den,UL_violations=num,
                         pooled_UL_busy_risk=num/den if den else None,UL_TX=float(g.underlay_transmissions.mean())))
    pd.DataFrame(risk).to_csv(folder/'exposure_diagnostics.csv',index=False)
    cubes={metric:np.array([[[df[(df.method==m)&(df.speed_kmh==v)&(df.policy_seed==p)].sort_values('evaluation_seed')[metric].to_numpy()
                            for p in [1,3,5]] for v in [30,60,120]] for m in METHODS]) for metric in METRICS}
    rng=np.random.default_rng(2026101702); stats=[]
    for metric,cube in cubes.items():
        if not np.isfinite(cube).all(): raise ValueError('undefined primary metric; inspect raw denominators before figure')
        draws=[]
        for chunk in range(20):
            pi=rng.integers(0,3,(500,3)); ti=rng.integers(0,25,(500,25))
            draws.append(cube[:,:,pi[:,:,None],ti[:,None,:]].mean(axis=(-1,-2)))
        boot=np.concatenate(draws,axis=-1)  # method,speed,10000 paired resamples
        means=cube.mean(axis=(-1,-2))
        for mi,m in enumerate(METHODS[1:],1):
            delta=boot[0]-boot[mi]; observed=means[0]-means[mi]
            for vi,v in enumerate([30,60,120]):
                lo,hi=np.quantile(delta[vi],[.025,.975])
                change=delta[vi]-delta[1]; clo,chi=np.quantile(change,[.025,.975])
                stats.append(dict(metric=metric,baseline=m,speed_kmh=v,ESN_minus_baseline=observed[vi],
                    low95=float(lo),high95=float(hi),change_from60=observed[vi]-observed[1],
                    change_low95=float(clo),change_high95=float(chi)))
    pd.DataFrame(stats).to_csv(folder/'paired_differences.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(10.2,2.8))
    colors=['#2166ac','#d95f02','#1b9e77','#7570b3']; markers=['o','s','^','D']
    for ax,metric,title,scale in zip(axes,METRICS,['Per-VT goodput (Mbps)','PLR (%)','PU-active violation (%)'],[1,100,100]):
        for m,label,color,marker in zip(METHODS,LABELS,colors,markers):
            means=[summary.loc[(m,v),(metric,'mean')]*scale for v in [30,60,120]]
            sd=[summary.loc[(m,v),(metric,'std')]*scale for v in [30,60,120]]
            ax.errorbar([30,60,120],means,yerr=sd,label=label,color=color,marker=marker,capsize=2,lw=1.2,ms=4)
        ax.set(xlabel='Speed (km/h)',ylabel=title,xticks=[30,60,120]);ax.grid(alpha=.2)
    axes[0].legend(fontsize=7,frameon=False)
    fig.tight_layout()
    plot=ROOT/ctx['contract']['planned_figure_root'];plot.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:fig.savefig(plot/f'mobility_four_methods.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    caption=('Four backbones under the registered VT-PU Reference configuration. Policies trained at60km/h are frozen across30/60/120km/h. '
             'Markers: equal-policy means; error bars: sample SD over3 training replicates, each averaged over25 common development traces. '
             'P2 uses known Markov parameters; ideal control-plane timing. PU risk uses actual OL+UL interference per busy PU channel-slot. '
             '150 ESN60/120 episodes are reused with source hashes. Dyna includes the registered mobility77 adapter; no unseen-confirmation claim.')
    (plot/'caption.txt').write_text(caption+'\n',encoding='utf-8')
    outputs={str(p):sha(p) for p in [*folder.glob('*.csv'),*plot.glob('mobility_four_methods.*'),plot/'caption.txt']}
    return save(ctx,ctx['root']/'analysis_manifest.json',dict(passed=True,episodes=900,outputs=outputs,
        uncertainty='exploratory paired policy/whole-trace bootstrap; fixed reused development pool',
        visual_qa_pending=True,paper_modified=False))
