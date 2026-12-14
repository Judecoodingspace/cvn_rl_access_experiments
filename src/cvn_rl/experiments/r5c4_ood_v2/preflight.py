"""Real frozen-model technical acceptance; exclusively independent preflight seeds."""
import shutil
import subprocess
import sys
import time
import numpy as np
from . import data,targets,lifecycle,reporting
from .predictors import Pair
from .protocol import (ROOT,DOC,CASES,inside,read,sha,seal,write,load_seal,load_bundle,
                       save_bundle,verify_files,progress,resources,disk_bytes,writer,array_hash)


def protected_sources():
    snapshot=read(DOC/'audits/scientific_source_snapshot_v2_20261018.json')
    excluded='r2c5_mobility/design/current_contract_entry_20261018.md'
    records=snapshot['sources_at_review_start']
    files={r['path']:r['sha256'] for r in records if not r['path'].replace('\\','/').endswith(excluded)}
    verify_files(files)
    return dict(verified=len(files),excluded_activity_pointer=excluded,files=files)


def shifts(ctx):
    seed=941301
    baseline,bm=load_bundle(ctx,'components/physical/R0_s941301')
    pu,um=load_bundle(ctx,'components/occupancy/R0_s941301')
    ex,em=load_bundle(ctx,'components/exogenous/R0_s941301')
    proof=[]
    # Regenerate every declared condition before accepting owner aliases. No extra forwards.
    for case in CASES:
        a,m=data.physical(ctx,seed,case)
        b,n=data.occupancy(ctx,seed,case)
        dp=lifecycle.owner(case,seed,'dqi'); op=lifecycle.owner(case,seed,'occupancy')
        _,dm=load_bundle(ctx,f'components/physical/{dp}')
        _,om=load_bundle(ctx,f'components/occupancy/{op}')
        assert m['feature_hash']==dm['feature_hash'] and m['rate_hash']==dm['rate_hash'],case
        assert n['idle_hash']==om['idle_hash'],case
        if case in ['M1','M2','M3','C1','C2','J1']:
            assert m['feature_hash']!=bm['feature_hash'],case
        if case in ['P1','P2','P3','J1']:
            assert n['idle_hash']!=um['idle_hash'],case
        _,xm=load_bundle(ctx,f'components/exogenous/{case}_s{seed}')
        if case in ['S1','S2']:
            assert xm['sensing_hash']!=em['sensing_hash'] and xm['arrival_hash']==em['arrival_hash']
        if case in ['L1','L2']:
            assert xm['arrival_hash']!=em['arrival_hash'] and xm['sensing_hash']==em['sensing_hash']
        if case=='J1':
            assert m['prefix_2700_hash']==bm['prefix_2700_hash']
            assert n['prefix_2700_hash']==um['prefix_2700_hash']
            assert np.all(a['speed_kmh'][:2700]==60) and np.all(a['speed_kmh'][2700:]==120)
            by,_=load_bundle(ctx,'targets/R0_s941301'); jy,_=load_bundle(ctx,'targets/J1_s941301')
            safe=targets.DECISIONS+99<2700
            assert np.array_equal(by['y'][safe],jy['y'][safe])
            # A future-window label is allowed to change before the regime boundary.
        if case=='M3':
            assert np.all(a['speed_kmh'][:2200]==60)
            assert np.all(a['speed_kmh'][2200:3700]==30) and np.all(a['speed_kmh'][3700:]==120)
        position,velocity,speed,g=data.geometry(seed,case)
        assert g['tau_slots']==int(data.rng(seed,54004).integers(0,4481))*10
        roundoff=8*np.finfo(np.float64).eps*np.max(np.abs(position))
        assert np.allclose(np.diff(position[:,:,0],axis=0),velocity[:-1,:,0]*.001,rtol=0,atol=roundoff)
        proof.append(dict(case=case,feature_hash=m['feature_hash'],idle_hash=n['idle_hash'],
                          tau_slots=m['tau_slots'],busy_fraction=n['busy_fraction'],
                          independent_regeneration_matches_owner=True))
    return dict(all_cases=proof,extra_physical_generations=14,extra_pu_generations=14,
                extra_forward_windows=0)


def causal_and_batch(ctx,pair):
    a,_=load_bundle(ctx,'components/physical/R0_s941301')
    b,_=load_bundle(ctx,'components/occupancy/R0_s941301')
    updates=np.asarray([200,210])
    dp=pair.predict_dqi(a['features'],updates,batch=1)
    dq=pair.predict_dqi(a['features'],updates,batch=2)
    old=pair.dqi.predict_windows(a['features'],updates,batch_size=2)
    op=pair.predict_occupancy(b['idle'],updates,batch=1)
    oq=pair.predict_occupancy(b['idle'],updates,batch=20)
    original=np.stack([pair.occ.predict(b['idle'][u-50:u]) for u in updates])
    differences=dict(dqi_batch=float(np.max(np.abs(dp-dq))),dqi_original=float(np.max(np.abs(dq-old))),
        occupancy_batch=float(np.max(np.abs(op-oq))),occupancy_original=float(np.max(np.abs(oq-original))))
    assert max(differences.values())<=1e-6,differences
    fa=a['features'].copy(); fb=b['idle'].copy()
    # At u=200, even the current slot is future relative to the allowed input cutoff.
    fa[200:]=np.flip(fa[200:],axis=0)*.7
    fb[200:]=~fb[200:]
    p=pair.predict_dqi(a['features'],[200]); q=pair.predict_dqi(fa,[200])
    r=pair.predict_occupancy(b['idle'],[200]); s=pair.predict_occupancy(fb,[200])
    assert np.array_equal(p,q) and np.array_equal(r,s),'future entered predictor input'
    # J1 update at the change has identical history but may have a different current target.
    j,_=load_bundle(ctx,'predictions/dqi/J1_s941301'); base,_=load_bundle(ctx,'predictions/dqi/R0_s941301')
    jo,_=load_bundle(ctx,'predictions/occupancy/J1_s941301'); bo,_=load_bundle(ctx,'predictions/occupancy/R0_s941301')
    before=targets.UPDATES<=2700
    assert np.array_equal(j['p'][before],base['p'][before])
    assert np.array_equal(jo['p'][before],bo['p'][before])
    pair.assert_frozen()
    return dict(batch_tolerance=1e-6,maximum_absolute_differences=differences,
                future_counterfactual_bitwise_equal=True,j1_history_cutoff_checked_through_update=2700,
                direct_original_wrapper_windows=dict(dqi=2,occupancy=20))


def recovery(ctx,pair):
    child=ctx | {'root':inside(ctx,'technical_recovery'),'started':time.perf_counter()}
    before=(pair.dqi_windows,pair.occupancy_windows)
    with writer(child):
        try:
            lifecycle.evaluate(child,pair,stop_after=1)
        except InterruptedError:
            pass
        else:
            raise AssertionError('cancellation hook did not interrupt')
        marker=inside(child,'tasks/R0_s941301/complete.json')
        identity=sha(marker)
        committed=(pair.dqi_windows,pair.occupancy_windows)
        lifecycle.run_case(child,pair,'R0',941301,1,16)
        assert identity==sha(marker) and committed==(pair.dqi_windows,pair.occupancy_windows)
        try:
            reporting.report(child)
        except ValueError as exc:
            assert 'incomplete' in str(exc)
        else:
            raise AssertionError('incomplete matrix published')
        try:
            with writer(child):
                raise AssertionError('concurrent writer accepted')
        except OSError:
            pass
        source=inside(child,'predictions/dqi/R0_s941301/arrays.npz')
        saved=source.read_bytes()
        broken=bytes([saved[0]^1])+saved[1:]
        source.write_bytes(broken)
        try:
            load_bundle(child,'predictions/dqi/R0_s941301')
        except ValueError as exc:
            assert 'damaged' in str(exc)
        else:
            raise AssertionError('corrupted array accepted')
        finally:
            source.write_bytes(saved)
        load_bundle(child,'predictions/dqi/R0_s941301')
    return dict(cancellation_after_committed_case=True,resume_skips_without_forward=True,
        incomplete_report_refused=True,concurrent_writer_refused=True,corrupt_array_refused=True,
        extra_dqi_windows=pair.dqi_windows-before[0],extra_occupancy_windows=pair.occupancy_windows-before[1],
        output_bytes=disk_bytes(child['root']))


def tests(ctx):
    names=[f'tests/test_r5c4_ood_v2_{k}.py' for k in ['protocol','data','metrics','lifecycle']]
    command=[sys.executable,'-m','pytest','-q',*names,'--basetemp',str(inside(ctx,'pytest_tmp'))]
    p=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    log=inside(ctx,'tests.log'); log.write_text(p.stdout,encoding='utf-8')
    if p.returncode:
        raise RuntimeError(f'targeted tests failed; see {log}\n{p.stdout[-3000:]}')
    return dict(command=command,exit_code=p.returncode,log_sha256=sha(log),summary=p.stdout.splitlines()[-1])


def training_support(ctx):
    """Read existing training features only; no retraining, resimulation or formal-seed access."""
    base=ROOT/'results/revision_round2/r2_r05c02_dqi_sensitivity_v2/data'
    manifest=read(base/'prepared_manifest.json')
    low=np.full(40,np.inf); high=-low.copy(); source={}; rows=0
    label_scalars=label_rows=zero=one=flat=top_ties=0
    for entry in manifest['entries']:
        if entry['split']!='train': continue
        path=base/entry['features']; expected=manifest['files'][entry['features']]
        assert sha(path)==expected,'existing training feature identity changed'
        x=np.load(path,mmap_mode='r',allow_pickle=False).reshape(-1,40)
        low=np.minimum(low,x.min(axis=0)); high=np.maximum(high,x.max(axis=0)); rows+=len(x)
        source[path.relative_to(ROOT).as_posix()]=expected
        label_path=base/'targets/T00/train'/f"{entry['seed']}.npy"
        label_key=str(label_path.relative_to(base)); label_hash=manifest['files'][label_key]
        assert sha(label_path)==label_hash,'existing training label identity changed'
        source[label_path.relative_to(ROOT).as_posix()]=label_hash
        z=np.load(label_path,allow_pickle=False)
        y=np.clip(z/ctx['contract']['models']['dqi']['r_ref_mbps'],0,1)
        label_scalars+=y.size; label_rows+=len(y)
        zero+=int((y==0).sum()); one+=int((y==1).sum())
        flat+=int((np.ptp(y,axis=1)<=1e-8).sum())
        top_ties+=int(((np.abs(y-y.max(axis=1,keepdims=True))<=1e-8).sum(axis=1)>1).sum())
    comparisons=[]
    for path in inside(ctx,'components/physical').glob('*/manifest.json'):
        a,m=load_bundle(ctx,path.parent.relative_to(ctx['root']))
        x=a['features'].reshape(-1,40)
        outside=(x<low)|(x>high)
        comparisons.append(dict(owner=path.parent.name,tau_slots=m['tau_slots'],
            fraction_outside_empirical_train_range_by_feature=outside.reshape(-1,10,4).mean(axis=(0,1)).tolist(),
            rho_range=[float(x[:,3::4].min()),float(x[:,3::4].max())]))
    return seal(ctx,inside(ctx,'training_support.json'),dict(train_feature_files=source,rows=rows,
        existing_train_label_diagnostics=dict(rows=label_rows,scalar_labels=label_scalars,
            zero_fraction=zero/label_scalars,one_fraction=one/label_scalars,
            constant_row_fraction=flat/label_rows,top_tie_row_fraction=top_ties/label_rows),
        feature_min=low.tolist(),feature_max=high.tolist(),comparisons=comparisons,
        interpretation='Empirical support overlap is diagnostic; it does not certify ID or reality. No time origins were selected using performance.'))


def run(ctx):
    if not ctx['preflight']:
        raise ValueError('preflight namespace required')
    formal=ROOT/ctx['cfg']['output_root']
    formal_before=formal.exists()
    start=time.perf_counter()
    progress(ctx,'preflight_tests',announce=True)
    old=protected_sources(); test_result=tests(ctx)
    pair=Pair(ctx)
    counts=[sum(p.numel() for p in m.parameters()) for m in [pair.dqi.model,pair.occ.model]]
    assert counts==[104970,21441],counts
    evaluation=lifecycle.evaluate(ctx,pair)
    evaluation['loaded_owner_windows']=dict(dqi=9*500,occupancy=7*500*10)
    physical_count=len(list(inside(ctx,'components/physical').glob('*/manifest.json')))
    occ_count=len(list(inside(ctx,'components/occupancy').glob('*/manifest.json')))
    assert physical_count==9 and occ_count==7
    progress(ctx,'preflight_shifts',completed_cases=16,total_cases=16,announce=True)
    shift=shifts(ctx)
    support=training_support(ctx)
    before=(pair.dqi_windows,pair.occupancy_windows)
    causal=causal_and_batch(ctx,pair)
    causal['extra_adapter_windows']=dict(dqi=pair.dqi_windows-before[0],occupancy=pair.occupancy_windows-before[1])
    progress(ctx,'preflight_recovery',completed_cases=16,total_cases=16,announce=True)
    recover=recovery(ctx,pair)
    progress(ctx,'preflight_report',completed_cases=16,total_cases=16,announce=True)
    report=reporting.report(ctx)
    pair.assert_frozen(); protected_sources(); verify_files(ctx['sources'])
    measured=resources(ctx)
    science_bytes=sum(disk_bytes(inside(ctx,d)) for d in ['components','targets','predictions','tasks'])
    # Conservative 70/16 bound exceeds the exact 35/9 physical-owner expansion.
    projection=(science_bytes*70/16+16*1048576)*1.2
    assert projection<ctx['cfg']['max_output_mib']*1048576,'formal output projection exceeds cap'
    assert formal.exists()==formal_before,'preflight created formal output namespace'
    manifest_times={}
    for group in ['components/physical','components/occupancy','components/exogenous','targets','predictions/dqi','predictions/occupancy']:
        values=[read(p)['build_seconds'] for p in inside(ctx,group).glob('*/manifest.json')]
        manifest_times[group]=dict(count=len(values),seconds=sum(values))
    # Family-specific owner cost plus logical scoring/IO overhead and measured reporting.
    component_projection=0.
    formal_counts=[35,25,70,35,35,25]
    for group,count in zip(manifest_times,formal_counts):
        x=manifest_times[group]; component_projection+=x['seconds']/x['count']*count
    logical_elapsed=sum(read(p)['elapsed_s'] for p in inside(ctx,'tasks').glob('*/complete.json'))
    component_elapsed=sum(v['seconds'] for v in manifest_times.values())
    overhead=max(0,logical_elapsed-component_elapsed)*70/16
    # Original report duration measured on 16 cases; independent score rebuilding scales by cases.
    estimated_seconds=(component_projection+overhead+report['elapsed_s']*70/16+10)*1.2
    receipt=seal(ctx,inside(ctx,'preflight_receipt.json'),dict(passed=True,
        gates={f'G{i}':True for i in range(6)},gates_meaning=dict(G0='source protection and identity',
        G1='real frozen models, causal and batch checks',G2='all shifts and invariant aliases regenerated',
        G3='hand examples, analytic checks and independent scores',G4='16 complete real technical cases',
        G5='recovery, conflict, corruption refusal and complete report reconstruction'),
        protected=old,tests=test_result,model_parameter_counts=counts,evaluation=evaluation,shifts=shift,
        causal=causal,recovery=recover,training_support_hash=support['content_hash'],report_hash=report['content_hash'],resources=measured,
        formal_projection=dict(output_bytes_with_20pct_margin=projection,seconds_with_20pct_margin=estimated_seconds,
                               measured_component_times=manifest_times,logical_case_elapsed_s=logical_elapsed,
                               uncertainty='planning extrapolation, not statistical confidence interval'),
        logical_cases=16,logical_slots=84800,formal_cases_started=0,elapsed_s=time.perf_counter()-start))
    files={p.relative_to(ROOT).as_posix():sha(p) for p in [inside(ctx,'preflight_receipt.json'),inside(ctx,'tests.log'),inside(ctx,'report_verification.json'),inside(ctx,'training_support.json')]}
    for rel,value in report['files'].items():
        files[inside(ctx,rel).relative_to(ROOT).as_posix()]=value
    write(ROOT/ctx['cfg']['release'],dict(passed=True,signature=ctx['signature'],
        receipt=inside(ctx,'preflight_receipt.json').relative_to(ROOT).as_posix(),evidence_files=files,
        research_evidence=False,formal_cases_started=0))
    progress(ctx,'preflight_passed',completed_cases=16,total_cases=16,announce=True,
             elapsed_preflight_s=receipt['elapsed_s'],formal_projection=receipt['formal_projection'])
    return receipt
