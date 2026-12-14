"""Read-only analysis of sealed results; no fitting or checkpoint selection."""
from collections import defaultdict
import csv
import json
import numpy as np
from .protocol import ROOT,cfg,read,write,sha,output,require_frozen,status


def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k,v in r.items() if not isinstance(v,(list,dict))))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        writer.writeheader(); writer.writerows([{k:v for k,v in r.items() if k in keys} for r in rows])


def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r['task'],r['condition'],r['model'])].append(r)
    summaries=[]
    for (task,condition,model),rr in groups.items():
        s=dict(task=task,condition=condition,model=model,category=rr[0]['category'],
               family=rr[0]['family'],training_seed=rr[0]['training_seed'],selected=rr[0]['selected'],n_trajectories=len(rr))
        metrics=['mse','mae','spearman','tieaware_top1','meaningful_top1_random_tie_expectation','top1_set_uniform_expectation'] if task=='dqi' else ['bce','brier','accuracy','ece']
        for metric in metrics:
            values=[r.get(metric) for r in rr if r.get(metric) is not None]
            s[metric+'_mean']=float(np.mean(values)) if values else None
            s[metric+'_sd']=float(np.std(values,ddof=1)) if len(values)>1 else None
            s[metric+'_valid_trajectories']=len(values)
        if task=='dqi':
            for metric in ['ranking_valid_rows','spearman_valid_rows','meaningful_ranking_rows']:
                s[metric+'_total']=sum(r[metric] for r in rr)
        summaries.append(s)
    return summaries


def paired(rows,frozen):
    lookup={(r['task'],r['condition'],r['model'],r['seed']):r for r in rows}
    records=[]; generator=np.random.default_rng(20261028)
    for task in ['dqi','occupancy']:
        selected=frozen['selected'][task]; name=f"{selected['family']}_s{selected['training_seed']}"
        metrics=['mse','mae'] if task=='dqi' else ['bce','brier']
        comparisons=['legacy','neutral_half','train_constant','causal_past100ms'] if task=='dqi' else ['legacy','neutral_half','train_constant','last_state_smoothed','causal_markov50']
        conditions=list(dict.fromkeys(r['condition'] for r in rows if r['task']==task))
        for condition in conditions:
            for comparator in comparisons:
                for metric in metrics:
                    values=[]
                    for seed in cfg()['confirmation_environment_seeds']:
                        a=lookup.get((task,condition,name,seed)); b=lookup.get((task,condition,comparator,seed))
                        if a is not None and b is not None:
                            values.append(a[metric]-b[metric])
                    if not values:
                        continue
                    d=np.asarray(values)
                    if task=='dqi':
                        # Preserve the fixed equal-weight geometry strata in every resample.
                        ix=np.column_stack([generator.choice(np.flatnonzero(np.arange(len(d))%3==j),
                                              (10000,len(d)//3),replace=True) for j in range(3)])
                    else:
                        ix=generator.integers(0,len(d),(10000,len(d)))
                    lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
                    records.append(dict(task=task,condition=condition,selected_model=name,comparator=comparator,metric=metric,
                        n_paired_trajectories=len(d),delta_mean=float(d.mean()),delta_sd=float(d.std(ddof=1)),
                        descriptive_paired_bootstrap_low=float(lo),descriptive_paired_bootstrap_high=float(hi),
                        bootstrap_design='paired within time-origin strata' if task=='dqi' else 'paired entire trajectories',
                        trajectories_improved=int((d<0).sum()),interpretation='negative favors selected; descriptive intervals, no multiple-comparison significance claim'))
    return records


def plot_results(summaries,root,frozen):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lookup={(r['task'],r['condition'],r['model']):r for r in summaries}
    for task,metric in [('dqi','mse'),('occupancy','bce')]:
        conditions=[r['name'] for r in cfg()[task+'_confirmation']]
        sel=frozen['selected'][task]; name=f"{sel['family']}_s{sel['training_seed']}"
        fig,ax=plt.subplots(figsize=(11,4.2))
        display=['legacy',name,'causal_past100ms' if task=='dqi' else 'causal_markov50']
        for j,model in enumerate(display):
            values=[lookup[(task,k,model)][metric+'_mean'] for k in conditions]
            sd=[lookup[(task,k,model)][metric+'_sd'] for k in conditions]
            ax.errorbar(np.arange(len(conditions))+(j-1)*.15,values,yerr=sd,fmt='o',capsize=2,
                        label='selected checkpoint' if model==name else model)
        ax.set_xticks(range(len(conditions)),conditions,rotation=28,ha='right')
        ax.set_ylabel(metric.upper()+' (mean +/- trajectory SD)'); ax.grid(axis='y',alpha=.2); ax.legend()
        fig.tight_layout(); fig.savefig(root/'figures'/f'{task}_conditions.png',dpi=180); plt.close(fig)
        parent='speed_switch' if task=='dqi' else 'pu_switch'
        fig,ax=plt.subplots(figsize=(8,3.6))
        for model in display:
            rr=[r for r in summaries if r['task']==task and r['model']==model and r['condition'].startswith(parent+'::bin_')]
            rr.sort(key=lambda r:int(r['condition'].split('::bin_')[1].split('_')[0]))
            times=[(int(r['condition'].split('::bin_')[1].split('_')[0])+125)/1000 for r in rr]
            ax.plot(times,[r[metric+'_mean'] for r in rr],marker='.',label='selected checkpoint' if model==name else model)
        for t in ([1.5,3.25] if task=='dqi' else [2.5]):
            ax.axvline(t,ls='--',color='gray',lw=.8)
        ax.set_xlabel('Time from scoring start (s)'); ax.set_ylabel(metric.upper()+'; 250-ms bins')
        ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(root/'figures'/f'{task}_nonstationary.png',dpi=180); plt.close(fig)
    # Probability reliability: bin counts aggregate, not average of sparse per-trace ECEs.
    rows=read(root/'per_trace_results.json')
    sel=frozen['selected']['occupancy']; name=f"{sel['family']}_s{sel['training_seed']}"
    fig,axs=plt.subplots(1,3,figsize=(10,3.2))
    for ax,condition in zip(axs,['covered_periodic_50','unseen_markov_008_012','unseen_semimarkov']):
        ax.plot([0,1],[0,1],'--',color='gray',lw=.8)
        for model in ['legacy',name,'causal_markov50']:
            rr=[r for r in rows if r['task']=='occupancy' and r['condition']==condition and r['model']==model]
            points=[]
            for i in range(10):
                bins=[r['calibration'][i] for r in rr]; count=sum(b['count'] for b in bins)
                if count:
                    points.append((sum(b['probability']*b['count'] for b in bins if b['count'])/count,
                                   sum(b['frequency']*b['count'] for b in bins if b['count'])/count))
            ax.plot([p[0] for p in points],[p[1] for p in points],'.-',label='selected' if model==name else model)
        ax.set_title(condition,fontsize=9); ax.set_xlabel('Predicted idle probability'); ax.set_ylabel('Observed fraction')
    axs[-1].legend(fontsize=7); fig.tight_layout(); fig.savefig(root/'figures/occupancy_calibration.png',dpi=180); plt.close(fig)


def create_report():
    frozen=require_frozen(); root=output(); c=cfg(); (root/'figures').mkdir(exist_ok=True)
    rows=read(root/'per_trace_results.json'); summaries=summarize(rows); comparisons=paired(rows,frozen)
    csv_write(root/'tables/per_trace_metrics.csv',rows)
    csv_write(root/'tables/condition_summary.csv',summaries)
    csv_write(root/'tables/paired_comparisons.csv',comparisons)
    training=read(root/'training_summary.json'); variability=[]
    for task in ['dqi','occupancy']:
        metric='mse' if task=='dqi' else 'bce'
        for family in c[task+'_candidates']:
            for condition in c[task+'_confirmation']:
                rr=[r for r in summaries if r['task']==task and r['family']==family and r['condition']==condition['name']]
                values=[r[metric+'_mean'] for r in rr]
                variability.append(dict(task=task,family=family,condition=condition['name'],training_seeds=len(values),
                    mean_of_seed_means=float(np.mean(values)),sd_across_seed_means=float(np.std(values,ddof=1)),
                    minimum_seed_mean=min(values),maximum_seed_mean=max(values),
                    independent_repeats='3 training seeds conditional on shared data; 12 environment trajectories separately'))
    csv_write(root/'tables/training_seed_variability.csv',variability)
    csv_write(root/'tables/training_records.csv',training)
    # Factorial effects are descriptive within paired training seeds and matching data budget.
    factorial=[]
    for seed in c['training_seeds']:
        for condition in c['dqi_confirmation']:
            key=condition['name']
            rr={r['family']:r['mse_mean'] for r in summaries if r['task']=='dqi' and r['condition']==key and r['training_seed']==seed}
            factorial.append(dict(condition=key,training_seed=seed,
                scaling_effect_single=rr['single_bounded']-rr['single_standard'],
                scaling_effect_mixed=rr['mixed_bounded']-rr['mixed_standard'],
                coverage_effect_standard=rr['mixed_standard']-rr['single_standard'],
                coverage_effect_bounded=rr['mixed_bounded']-rr['single_bounded'],
                interaction=(rr['mixed_bounded']-rr['mixed_standard'])-(rr['single_bounded']-rr['single_standard'])))
    csv_write(root/'tables/dqi_factorial_effects.csv',factorial)
    plot_results(summaries,root,frozen)
    lines=['# Frozen-deployment predictor research: completed evaluation','',
        '训练、验证及选模后才生成最终确认集；原模型、正式论文、response 和旧结果未替换。DQI 采用预先固定的时间原点分层总体，与旧表的均匀时间原点总体不同；只在本研究匹配轨迹上直接比较新旧模型。',
        'Final confirmation trajectories were generated only after training, validation and checkpoint selection were sealed. Existing models and manuscript results were not replaced.','',
        '## Selected checkpoints / 选定模型','']
    for task,sel in frozen['selected'].items():
        lines.append(f"- {task}: `{sel['model_path']}`; validation family mean={sel['family_mean_validation_loss']:.6f}; selected before confirmation access.")
    lines += ['', '## Condition results / 分条件结果','',
              '| Task / condition | Legacy | Selected | Causal baseline | Selected minus legacy (paired 95% descriptive interval) |',
              '|---|---:|---:|---:|---:|']
    lookup={(r['task'],r['condition'],r['model']):r for r in summaries}
    for task in ['dqi','occupancy']:
        metric='mse' if task=='dqi' else 'bce'; sel=frozen['selected'][task]; name=f"{sel['family']}_s{sel['training_seed']}"
        for condition in c[task+'_confirmation']:
            k=condition['name']; a=lookup[(task,k,'legacy')]; b=lookup[(task,k,name)]
            base=lookup[(task,k,'causal_past100ms' if task=='dqi' else 'causal_markov50')]
            comp=next(r for r in comparisons if r['task']==task and r['condition']==k and r['metric']==metric and r['comparator']=='legacy')
            lines.append(f"| {task}: {k} | {a[metric+'_mean']:.5f} | {b[metric+'_mean']:.5f} | {base[metric+'_mean']:.5f} | {comp['delta_mean']:+.5f} [{comp['descriptive_paired_bootstrap_low']:+.5f}, {comp['descriptive_paired_bootstrap_high']:+.5f}] |")
    lines += ['', '## Interpretation and boundaries / 判读与边界','',
        '- Speeds 30/60/120 km/h are exposed in this study design: mixed candidates train on all three; single-speed candidates train on 60 and are validated on 30/60/120. Their rows are new-trajectory evaluation, not untouched unseen-speed transfer. Speeds 45/90 are held-out interpolation; 15/150 are held-out extrapolation relative to the study training range. The new piecewise trajectory uses only held-out speeds.',
        '- PU covered parameter rows are new trajectories. New periodic/Markov parameters are within-process transfer. Semi-Markov is the only entirely unseen process family in this study. Switching is not online parameter learning.',
        '- DQI uses equal-weight near/middle/far time-origin strata, not the old uniformly sampled time-origin population. Model differences are directly comparable within this study on identical trajectories. Do not compare its raw condition means directly to Table III as a model effect.',
        '- A negative paired loss difference favors the selected checkpoint. Intervals are descriptive trajectory bootstrap intervals (n=12); no independence is assigned to overlapping windows or channels and no multiple-comparison significance claim is made.',
        '- All three training seeds and all candidate families are retained, including adverse results. The representative checkpoint is fixed across every condition; the table is not an oracle per-condition model selection.',
        '- Low DQI MSE is insufficient when labels saturate or have little channel contrast. Consult meaningful_ranking_rows and tie-aware/random-tie top-1 metrics together with the causal-persistence comparator. A model losing to persistence has not established incremental forecast value for that condition.',
        '- BCE depends on process predictability. Compare each condition with train-fixed probability, smoothed/hard last-state and same-history causal Markov estimates. The offline known-Markov KL/excess-Brier diagnostics are explanatory and never feed inference.',
        '- The original reference scale and target definition are unchanged for every DQI comparison. Above 120 km/h the existing coherence formula clips at zero; extrapolation beyond that point includes loss of speed information in this descriptor.',
        '- No recovery-time threshold was defined or claimed; 250-ms time bins and pre/post segments are reported. DQI future windows crossing a change are separated from within-regime windows.',
        '- No imperfect-BS-history, sensing corruption, new propagation family, E2E policy rollout, real-road validation or goodput/PLR/PU-protection improvement is established by this study.',
        '', '## Reproducibility / 复现','',
        'See docs/predictor_generalization_20261028/design.md and commands.md. All numerical records, raw targets, prediction probabilities and hashes are included. Verification reopens saved probabilities and independently rescales each score; no training is performed during verification.','']
    (root/'completion_review.md').write_text('\n'.join(lines),encoding='utf-8')
    files={p.relative_to(root).as_posix():sha(p) for folder in ['models','data','predictions','tables','figures','diagnostics']
           for p in (root/folder).rglob('*') if p.is_file()}
    for name in ['study_frozen.json','preflight.json','initial_identity.json','per_trace_results.json','completion_review.md','training_summary.json']:
        files[name]=sha(root/name)
    write(root/'artifact_manifest.json',dict(files=files,config_hash=sha(ROOT/'configs/predictor_generalization_20261028.json'),
          confirmation_cases_dqi=96,confirmation_cases_occupancy=120,training_runs=21,
          scientific_claim='conditional simulator predictor performance only; report adverse and baseline-relative outcomes'))
    status('report_complete',rows=len(rows),artifacts=len(files))
