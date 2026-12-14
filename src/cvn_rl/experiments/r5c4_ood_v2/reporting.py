"""Candidate artifacts, trace-level uncertainty and reconstruction from saved raw arrays."""
import csv
import io
import time
import numpy as np
from . import reference_metrics,targets
from .lifecycle import task_list,owner
from .protocol import (DOC,inside,load_seal,load_bundle,seal,sha,verify_files,replace)

MAIN = [('dqi','mse'),('dqi','listnet'),('occupancy','bce'),('occupancy','accuracy')]


def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix('.partial')
    with temp.open('w',encoding='utf-8',newline='') as stream:
        w = csv.DictWriter(stream,keys); w.writeheader(); w.writerows(rows)
    replace(temp,path)


def text_write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(path.suffix+'.partial')
    temp.write_text(text,encoding='utf-8'); replace(temp,path)


def statistics(values):
    a = np.asarray(values,float)
    return dict(mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else None,n=len(a))


def uncertainty(differences):
    a = np.asarray(differences,float)
    out = statistics(a)
    if len(a)>1:
        rng = np.random.default_rng(20261018)
        means = a[rng.integers(len(a),size=(10000,len(a)))].mean(axis=1)
        out.update(ci_low=float(np.quantile(means,.025)),ci_high=float(np.quantile(means,.975)))
    else:
        out.update(ci_low=None,ci_high=None)
    return out


def render(ctx,history,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    title = 'TECHNICAL PREFLIGHT ONLY - NOT RESEARCH EVIDENCE' if ctx['preflight'] else 'Frozen predictor shift evaluation - candidate table'
    rows = [['A: Historical Fig. 4 validation','','','','']]
    for h in history:
        rows.append([h['model'],f"{float(h['val_mse']):.5f}",f"{float(h['val_listnet_loss']):.5f}",
                     f"{float(h['val_loss']):.5f}",f"{100*float(h['val_accuracy']):.2f}"])
    rows.append(['B: Frozen predictor shifts','','','',''])
    def value(case,kind,key,scale=1):
        r = next(x for x in summary if x['panel']=='B' and x['case']==case and x['metric']==kind+'_'+key)
        spec='.3g' if key=='mse' else '.2f' if key=='accuracy' else '.5f'
        return format(scale*r['mean'],spec)+(f" +/- {format(scale*r['sd'],spec)}" if r['sd'] is not None else ' (n=1)')
    for case in dict.fromkeys(c for c,s in task_list(ctx)):
        rows.append([case,value(case,'dqi','mse'),value(case,'dqi','listnet'),
                     value(case,'occupancy','bce'),value(case,'occupancy','accuracy',100)])
    fig,ax = plt.subplots(figsize=(12,9)); ax.axis('off')
    fig.suptitle(title,fontsize=13,y=.97)
    table = ax.table(cellText=rows,colLabels=['Case / model','DQI MSE','ListNet (A: prob; B: logit)','Occ. BCE','Occ. accuracy (%)'],
        colWidths=[.30,.17,.20,.17,.16],cellLoc='center',bbox=[0,.13,1,.82])
    table.auto_set_font_size(False); table.set_fontsize(8.5)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#cbd5e1'); cell.set_linewidth(.5)
        if r in [0,1,6]:
            cell.set_facecolor('#e2e8f0'); cell.get_text().set_weight('bold')
    note = ('A retains original single-run validation values; no recomputation or SD. A/B model versions differ.\n'
            'A/B ListNet losses are not directly comparable. B uses T00 DQI and frozen neural occupancy.\n'
            'B reference R0: time-origin-sampled nominal reference, not certified strict ID. Raw fresh predictions.\n'
            'B mean +/- sample SD across trajectories. S1/S2/L1/L2 show input-interface invariance only.\n'
            'Five trajectories give descriptive uncertainty; no policy learning, rollout or end-to-end adaptability evidence.')
    if ctx['preflight']:
        note += '\nTechnical seeds only: n=1 except R0/J1 n=2. Do not use these values in the manuscript.'
    fig.text(.06,.055,note,fontsize=9,linespacing=1.5)
    directory = inside(ctx,'figures'); directory.mkdir(parents=True,exist_ok=True)
    for suffix in ['pdf','png']:
        path = directory/f'predictor_shift_summary.{suffix}'
        temp = path.with_suffix('.partial')
        fig.savefig(temp,format=suffix,dpi=180,bbox_inches='tight'); replace(temp,path)
    plt.close(fig)


def report(ctx):
    started = time.perf_counter()
    records = []
    rebuilt = []
    for case,seed in task_list(ctx):
        task = f'{case}_s{seed}'
        done = inside(ctx,f'tasks/{task}/complete.json')
        if not done.exists():
            raise ValueError(f'cannot publish incomplete matrix; missing {task}')
        m = load_seal(ctx,done)
        verify_files({inside(ctx,k):v for k,v in m['files'].items()})
        record = load_seal(ctx,inside(ctx,f'tasks/{task}/metrics.json'))
        # Independent scorer receives only the saved probabilities and labels.
        dp = owner(case,seed,'dqi'); op = owner(case,seed,'occupancy')
        pd,_ = load_bundle(ctx,f'predictions/dqi/{dp}')
        po,_ = load_bundle(ctx,f'predictions/occupancy/{op}')
        y,_ = load_bundle(ctx,f'targets/{dp}')
        idle,_ = load_bundle(ctx,f'components/occupancy/{op}')
        for role in ['fresh','held']:
            dd = pd['p'] if role=='fresh' else np.repeat(pd['p'],10,axis=0)
            oo = po['p'] if role=='fresh' else np.repeat(po['p'],10,axis=0)
            ty = y['y'][::10] if role=='fresh' else y['y']
            to = idle['idle'][targets.UPDATES if role=='fresh' else targets.DECISIONS]
            for kind,p,t in [('dqi',dd,ty),('occupancy',oo,to)]:
                errors = reference_metrics.compare(p,t,kind,record[role][kind])
                rebuilt.append(dict(task=task,role=role,kind=kind,max_abs_error=max(errors.values())))
        records.append(record)
    history = list(csv.DictReader(io.StringIO((DOC/'audits/historical_fig4_rows_20261018.csv').read_text(encoding='utf-8-sig'))))
    summary = []
    for h in history:
        for kind,key,column in [('dqi','mse','val_mse'),('dqi','listnet','val_listnet_loss'),('occupancy','bce','val_loss'),('occupancy','accuracy','val_accuracy')]:
            summary.append(dict(panel='A',case=h['model'],metric=kind+'_'+key,mean=float(h[column]),sd=None,n=1,
                definition='original_validation_probability_scale_ListNet',source=h['dqi_source' if kind=='dqi' else 'occupancy_source']))
    if ctx['preflight']:
        support_path=inside(ctx,'training_support.json')
    else:
        from .protocol import ROOT,read
        release=read(ROOT/ctx['cfg']['release'])
        support_path=(ROOT/release['receipt']).parent/'training_support.json'
    support=load_seal(ctx|{'preflight':True},support_path)
    low,high=np.asarray(support['feature_min']),np.asarray(support['feature_max'])
    traces,diagnostics,segments = [],[],[]
    for r in records:
        for role in ['fresh','held']:
            row = dict(case=r['case_id'],seed=r['seed'],tau_slots=r['tau_slots'],role=role,
                       dqi_owner=r['alias']['dqi_owner'],occupancy_owner=r['alias']['occupancy_owner'],
                       dqi_input_hash=r['alias']['dqi_input_hash'],occupancy_input_hash=r['alias']['occupancy_input_hash'],
                       signature=ctx['signature'],research_evidence=not ctx['preflight'])
            row.update(data_role='technical_preflight' if ctx['preflight'] else 'frozen_shift_test',
                model_pair='T00_DQI_plus_neural_occupancy',dqi_model_sha256=ctx['contract']['models']['dqi']['sha256'],
                occupancy_model_sha256=ctx['contract']['models']['occupancy']['sha256'],
                preprocessing_semantic_hash=ctx['contract']['models']['dqi']['preprocessing_semantic_hash'],
                structural_invariance=r['case_id'] in ['S1','S2','L1','L2'])
            for kind,values in r[role].items():
                row.update({kind+'_'+k:v for k,v in values.items() if not isinstance(v,dict)})
                row.update({kind+'_raw_'+k:v for k,v in values['raw'].items()})
            traces.append(row)
        diagnostic = dict(case=r['case_id'],seed=r['seed'],normalized_input_abs_max=r['normalized_input_abs_max'],
                          busy_fraction=r['pu']['busy_fraction'],run_mean_channel0=r['pu']['channel0_run_mean'],
                          **r['normalized_input_abs_quantiles'],rho_min=r['rho_min'],rho_max=r['rho_max'])
        diagnostic.update({k:v for k,v in r['fresh']['dqi'].items() if k not in ['raw','mse','listnet']})
        a,_=load_bundle(ctx,'components/physical/'+r['alias']['dqi_owner'])
        x=a['features'].reshape(-1,40)
        outside=((x<low)|(x>high)).reshape(-1,10,4).mean(axis=(0,1))
        diagnostic.update(dict(zip(['snr_outside_train_fraction','rss_outside_train_fraction',
                                    'bandwidth_outside_train_fraction','rho_outside_train_fraction'],outside.tolist())))
        diagnostic['target_top_tie_fraction']=r['fresh']['dqi']['target_top_tie_rows']/r['fresh']['dqi']['raw']['row_count']
        diagnostic.update(r['analytic'] or {'analytic_reason':'not_a_registered_Markov_regime'})
        diagnostics.append(diagnostic)
        for segment in r['segments']:
            row = dict(case=r['case_id'],seed=r['seed'],cohort=segment['cohort'],role=segment['role'],rows=segment['rows'])
            for kind in ['dqi','occupancy']:
                row.update({kind+'_'+k:v for k,v in (segment[kind] or {}).items() if not isinstance(v,dict)})
            segments.append(row)
    for case in dict.fromkeys(r['case_id'] for r in records):
        for kind,key in MAIN:
            stat = statistics([r['fresh'][kind][key] for r in records if r['case_id']==case])
            summary.append(dict(panel='B',case=case,metric=kind+'_'+key,**stat,
                definition='raw_fresh_logit_ListNet; trajectories_are_repeats',source='tasks/*/metrics.json'))
    paired = []
    lookup = {(r['case_id'],r['seed']):r for r in records}
    for case in dict.fromkeys(r['case_id'] for r in records if r['case_id']!='R0'):
        for kind,key in MAIN:
            changes=[]
            for c,seed in task_list(ctx):
                if c!=case: continue
                delta=lookup[(c,seed)]['fresh'][kind][key]-lookup[('R0',seed)]['fresh'][kind][key]
                changes.append(delta)
                paired.append(dict(case=case,metric=kind+'_'+key,row_type='paired_trace',seed=seed,delta=delta,
                                   units='fraction; accuracy delta is not percentage points'))
            paired.append(dict(case=case,metric=kind+'_'+key,row_type='descriptive_trace_cluster_bootstrap',
                               **uncertainty(changes),bootstrap_samples=10000,bootstrap_seed=20261018,
                               interpretation='descriptive; five traces do not establish external validity'))
    tables = inside(ctx,'tables')
    for name,rows in [('predictor_shift_summary',summary),('per_trace_metrics',traces),('paired_changes',paired),
                      ('diagnostics',diagnostics),('nonstationary_segments',segments)]:
        csv_write(tables/(name+'.csv'),rows)
    lines = ['# Candidate predictor table', '', 'TECHNICAL PREFLIGHT ONLY; NOT RESEARCH EVIDENCE.' if ctx['preflight'] else 'All 70 cases verified. Candidate for author review.', '',
             'A preserves historical Fig. 4 validation values. B uses T00 DQI and the frozen neural occupancy checkpoint.',
             'A probability-scale and B logit-scale ListNet losses are not directly comparable.', '',
             '|Panel|Case/model|Metric|Mean|Sample SD|n traces|','|---|---|---|---:|---:|---:|']
    for r in summary:
        lines.append(f"|{r['panel']}|{r['case']}|{r['metric']}|{r['mean']:.8g}|{r['sd'] if r['sd'] is not None else 'NA'}|{r['n']}|")
    lines += ['', 'R0 is a nominal time-origin-sampled reference, not certified strict ID. S/L rows test interface invariance only.',
              'No end-to-end policy adaptability or real-world robustness conclusion follows from this table.']
    text_write(tables/'predictor_shift_summary.md','\n'.join(lines)+'\n')
    tex=['% Candidate only. A/B model versions and ListNet definitions differ.','\\begin{tabular}{lllrrr}',
         'Panel & Case & Metric & Mean & SD & $n$ \\\\', '\\hline']
    for r in summary:
        tex.append(f"{r['panel']} & {r['case']} & {r['metric'].replace('_', chr(92)+'_')} & {r['mean']:.6g} & "+(f"{r['sd']:.6g}" if r['sd'] is not None else '--')+f" & {r['n']} \\\\")
    tex.append('\\end{tabular}')
    text_write(tables/'predictor_shift_summary.tex','\n'.join(tex)+'\n')
    render(ctx,history,summary)
    text_write(inside(ctx,'evidence_map.md'),
        '# Evidence boundary\n\n'+('TECHNICAL ONLY: the following are validation artifacts, not reviewer evidence.\n\n' if ctx['preflight'] else '')+
        '|Concern|Direct output|Limit|\n|---|---|---|\n'
        '|PU traffic|P1/P2/P3/J1 neural occupancy and offline Markov diagnostic|Conditional simulated mechanisms only|\n'
        '|Mobility|M1/M2/M3/J1 T00 DQI; segment tables|Does not identify historical Fig.4 checkpoints|\n'
        '|Channel|C1/C2/J1 T00 DQI|No measured field-channel validation|\n'
        '|Sensing error / load|S1/S2/L1/L2 changed exogenous arrays; identical predictor inputs|Interface invariance, not system robustness|\n'
        '|Nonstationary adaptability|M3/J1 fresh/held and change cohorts|No RL policy rollout; end-to-end claim untested|\n\n'
        'For exact source context use the accepted contract and reviewer_evidence_map_v2_20261018.md. No analytic-P2 mobility result is relabelled as neural occupancy evidence.\n')
    text_write(inside(ctx,'response_material.md'),
        '# Draft response material; author review required\n\n'+
        ('TECHNICAL PREFLIGHT ONLY. Do not copy technical results into the response.\n\n' if ctx['preflight'] else '')+
        'We thank the reviewer for identifying the limitation of evaluation under matched simulation settings. '
        'We evaluate the existing frozen T00 DQI and neural occupancy predictors under the 14 registered conditions '
        'using five independently generated trajectories per condition, with common random numbers for paired comparisons. '
        '[INSERT VERIFIED FORMAL VALUES AND BOTH FAVORABLE AND UNFAVORABLE OBSERVATIONS.] '
        'The nominal reference is sampled over time origins and is not claimed to be a certified ID replay. '
        'The historical Fig.4 curves describe different training runs; the new table identifies the evaluated checkpoints explicitly. '
        'The sensing-error and load perturbations do not enter these predictor interfaces, and their unchanged scores show interface invariance only. '
        'These results characterize frozen predictor generalization and input response; they do not establish end-to-end policy adaptability.\n\n'
        'Interpretation rule: deterioration is evidence of a tested generalization limitation; small paired changes are conditional stability on these traces; '
        'ambiguous or variable changes remain inconclusive. Neither CI exclusion of zero nor technical test success establishes field validity. '
        'Preserve all conditions and seeds, including unfavorable results; qualify the scope without changing historical data or its conditional conclusions.\n')
    # Re-read exported numeric cells; presentation is checked against independently verified trace records.
    exported=list(csv.DictReader((tables/'predictor_shift_summary.csv').open(encoding='utf-8')))
    for actual,expected in zip(exported,summary):
        if float(actual['mean']) != expected['mean'] or int(actual['n'])!=expected['n']:
            raise ValueError('exported table differs from reconstructed scores')
    files = {p.relative_to(ctx['root']).as_posix():sha(p) for folder in ['tables','figures'] for p in inside(ctx,folder).glob('*') if p.is_file()}
    return seal(ctx,inside(ctx,'report_verification.json'),dict(
        expected_cases=len(task_list(ctx)),verified_cases=len(records),independent_reconstruction=rebuilt,
        historical_source_sha256=sha(DOC/'audits/historical_fig4_rows_20261018.csv'),files=files,
        elapsed_s=time.perf_counter()-started,passed=True))
