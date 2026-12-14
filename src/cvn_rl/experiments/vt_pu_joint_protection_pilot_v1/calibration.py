"""Independent physics-only calibration; held-out checks never tune parameters."""
from pathlib import Path
import numpy as np

from cvn_rl.experiments.vt_pu_robustness_v1 import protocol as original
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry, information_changes
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import causal_markov_theta
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_scenarios import observation_variant
from cvn_rl.simulation.revision_physics_spec import array_hash, digest, file_hash
from .protection import effective_report_age, age_margins, busy_posterior


def independent_case(ctx, cid, seed, split):
    c=ctx['config']; folder=ctx['root']/'calibration'/split/f'eval{seed}'/cid
    marker=folder/'case.json'; data_path=folder/'samples.npz'
    if marker.exists():
        meta=original.signed_read(marker,ctx);original.verify_files(meta['files'])
        with np.load(data_path,allow_pickle=False) as z:
            data={k:z[k] for k in z.files}
        if array_hash(data)!=meta['sample_array_hash']:
            raise ValueError('calibration sample array hash mismatch')
        return data,meta
    condition=next(x for x in ctx['base']['config']['conditions'] if x['condition_id']==cid)
    entry=world_entry(ctx['base']['formal']['entry'],condition)
    b=generate(entry,seed,c['calibration_slots'],10,f'joint_protection_{split}')
    b,entry=observation_variant(b,entry,information_changes(condition))
    start=c['calibration_warmup_slots'];a=b.arrays
    theta=causal_markov_theta(a['occupancy'],entry['traffic']['p01'],entry['traffic']['p10'],1,start_slot=50)['theta']
    data=dict(gain_ratio=a['gain_pu_true'][start:]/a['gain_pu_estimated'][start:],
        age_ms=effective_report_age(a,b.slots)[start:],sensing_idle=a['sensing_idle'][start:].astype(bool),
        occupancy=a['occupancy'][start:],theta=theta[start:])
    folder.mkdir(parents=True,exist_ok=True)
    temporary=folder/'samples.partial.npz';np.savez_compressed(temporary,**data);temporary.replace(data_path)
    meta=original.signed_write(marker,ctx,dict(condition_id=cid,seed=seed,split=split,
        entry=entry,source_physical_hash=b.physical_hash(),sample_array_hash=array_hash(data),
        slots=b.slots,scored_slots=b.slots-start,files={str(data_path):file_hash(data_path)},
        controller_training=False,evaluation_trace_used=False))
    return data,meta


def fit_parameters(samples,config,p_max_mw):
    """Fit only on fit samples. Paired worlds do not duplicate sensing counts."""
    edges=config['report_age_bin_edges_ms'];quantile=config['ul_gain_ratio_quantile']
    strata=[[] for _ in range(len(edges)+1)]
    detected=busy_count=false_alarm=idle_count=0
    for cid,seed,data in samples:
        bins=np.searchsorted(edges,data['age_ms'],side='right')
        for i in range(len(strata)):
            if np.any(bins==i):strata[i].append(data['gain_ratio'][bins==i].reshape(-1))
        if cid=='reference_60':
            busy=data['occupancy'][:,None,:];sense_busy=~data['sensing_idle']
            n=data['sensing_idle'].shape[1]
            detected+=int((sense_busy&busy).sum());busy_count+=int(busy.sum())*n
            false_alarm+=int((sense_busy&~busy).sum());idle_count+=int((~busy).sum())*n
    if not busy_count or not idle_count:
        raise ValueError('calibration requires busy and idle observations')
    margins=[];counts=[]
    for rows in strata:
        x=np.concatenate(rows) if rows else np.empty(0)
        counts.append(int(x.size))
        margins.append(max(4.,float(np.quantile(x,quantile,method='higher'))) if len(x) else None)
    fallback=max(x for x in margins if x is not None)
    margins=[fallback if x is None else x for x in margins]
    parameters=dict(age_bin_edges_ms=edges,age_margins=margins,bin_fit_sample_counts=counts,
        fallback_margin=fallback,ul_gain_ratio_quantile=quantile,p_max_mw=p_max_mw,
        sensing_pd=(detected+.5)/(busy_count+1),sensing_pfa=(false_alarm+.5)/(idle_count+1),
        sensing_probability_smoothing='add .5 success and .5 failure per Bernoulli count',
        ol_busy_posterior_max=config['ol_busy_posterior_max'],minimum_margin=4.,
        fit_seeds=config['calibration_fit_seeds'],check_seeds=config['calibration_check_seeds'],
        scope='reference60 and joint60 calibration mixture; age bins are observed covariates, not error-condition labels')
    parameters['parameter_hash']=digest(parameters)
    return parameters


def heldout_checks(samples,parameters):
    ul=[];ol=[]
    for cid,seed,data in samples:
        margins=age_margins(data['age_ms'],parameters)
        exceeded=data['gain_ratio']>margins[:,None,None]
        bins=np.searchsorted(parameters['age_bin_edges_ms'],data['age_ms'],side='right')
        for i in range(len(parameters['age_margins'])):
            x=exceeded[bins==i]
            if x.size:
                ul.append(dict(condition_id=cid,seed=seed,age_bin=i,candidates=int(x.size),
                    exceedances=int(x.sum()),rate=float(x.mean()),margin=parameters['age_margins'][i]))
        # Report-count sensitivity, not queue/controller-selected performance.
        for n in range(1,data['sensing_idle'].shape[1]+1):
            idle=data['sensing_idle'][:,:n,:].sum(axis=1)
            posterior=busy_posterior(data['theta'],idle,n-idle,parameters['sensing_pd'],parameters['sensing_pfa'])
            accepted=(data['theta']>.5)&(posterior<=parameters['ol_busy_posterior_max'])
            denominator=int(accepted.sum());numerator=int((accepted&data['occupancy']).sum())
            ol.append(dict(condition_id=cid,seed=seed,reports=n,accepted_channel_slots=denominator,
                busy_channel_slots=numerator,rate=numerator/denominator if denominator else None))
    return dict(ul_gain_ratio_coverage=ul,ol_report_count_sensitivity=ol,
        used_to_tune_parameters=False,selected_policy_risk_guarantee=False,
        note='Candidate coverage on three separate check traces; correlated slots and paired worlds are not independent repetitions.')


def calibrate(ctx):
    destination=ctx['root']/'calibration_frozen.json'
    if destination.exists():
        result=original.signed_read(destination,ctx);original.verify_files(result['files']);return result
    if (ctx['root']/'pilot_protocol_frozen.json').exists():
        raise ValueError('cannot recalibrate after evaluation freeze')
    if not original.signed_read(ctx['root']/'validation.json',ctx)['passed']:
        raise ValueError('behavior validation must precede calibration')
    c=ctx['config'];files={};data_by_split={}
    for split,seeds in [('fit',c['calibration_fit_seeds']),('check',c['calibration_check_seeds'])]:
        rows=[]
        for seed in seeds:
            for cid in c['condition_ids']:
                data,meta=independent_case(ctx,cid,seed,split);rows.append((cid,seed,data))
                marker=ctx['root']/'calibration'/split/f'eval{seed}'/cid/'case.json'
                files[str(marker)]=file_hash(marker);files.update(meta['files'])
                print(f'calibration {split} {seed} {cid}',flush=True)
        data_by_split[split]=rows
    parameters=fit_parameters(data_by_split['fit'],c,ctx['base']['formal']['entry']['physics']['p_max_mw'])
    checks=heldout_checks(data_by_split['check'],parameters)
    result=original.signed_write(destination,ctx,dict(parameters=parameters,heldout_checks=checks,files=files,
        fit_trace_seeds=c['calibration_fit_seeds'],check_trace_seeds=c['calibration_check_seeds'],
        generated_physical_cases=18,training_tasks=0,evaluation_records_used=0,
        sensing_count_note='reference/joint share sensing arrays; fit counts reference only once'))
    print('frozen calibration '+str({k:parameters[k] for k in ['age_margins','sensing_pd','sensing_pfa']}),flush=True)
    return result
