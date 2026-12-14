from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from cvn_rl.experiments.vt_pu_fixed_margin_sweep_v1 import engine
from cvn_rl.experiments.vt_pu_fixed_margin_sweep_v1.core import fixed_scaled_bundle, FIXED_KAPPA, CAP_KEYS, pooled_contrast
from cvn_rl.experiments.vt_pu_fixed_margin_joint_v1.core import fixed_bundle
from cvn_rl.experiments.vt_pu_current_figures_v1.engine import tasks,ROOT
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json


def test_only_lambda2_4_are_new_and_grid_is_300():
    c=read_json(engine.CONFIG);c['development_seeds']=[860101,860113,860125]
    rows=tasks(dict(config=c,seeds=c['evaluation_seeds']))
    assert len(rows)==len({r['task_id'] for r in rows})==300
    assert {r['factor'] for r in rows}=={2,4}
    assert {r['source_condition'] for r in rows}=={'joint_margin_2','high120_joint_margin_2'}
    assert c['combined_factors']==[1,2,4] and c['fixed_base_kappa']==FIXED_KAPPA


@pytest.fixture
def bundle():
    e=read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json')
    e=world_entry(e,dict(speed_kmh=60,changes={}))
    return generate(e,3301,30,10,'unit-fixed-sweep')


def test_lambda1_is_exact_old_builder_for_parent_replay(bundle):
    a,am=fixed_bundle(bundle,FIXED_KAPPA,1.)
    b,bm=fixed_scaled_bundle(bundle,1)
    assert a.physical_hash()==b.physical_hash() and a.spec_hash==b.spec_hash
    np.testing.assert_array_equal(am,bm)


@pytest.mark.parametrize('factor',[2,4])
def test_scaled_constant_kappa_and_only_cap_changes(bundle,factor):
    original=bundle.physical_hash()
    b,m=fixed_scaled_bundle(bundle,factor)
    np.testing.assert_array_equal(m,np.full(bundle.slots,FIXED_KAPPA*factor))
    for k in set(bundle.arrays)-CAP_KEYS:assert b.arrays[k] is bundle.arrays[k]
    assert bundle.physical_hash()==original
    expected=np.minimum(1.,bundle.arrays['pu_tolerance_mw'][:,None,:]/
        (FIXED_KAPPA*factor*bundle.arrays['gain_pu_estimated']))
    np.testing.assert_array_equal(expected,b.arrays['cap_mw'])


def test_recompute_before_clipping_and_do_not_read_truth_or_age(bundle):
    b=deepcopy(bundle);b.arrays['gain_pu_estimated'][:]=1e-12;b.arrays['cap_mw'][:]=.001
    a,_=fixed_scaled_bundle(b,4)
    assert (a.arrays['cap_mw']==1.).all()
    b.arrays['gain_pu_true']*=1000;b.arrays['cam_source_slot'][:]=0
    c,_=fixed_scaled_bundle(b,4)
    np.testing.assert_array_equal(a.arrays['cap_mw'],c.arrays['cap_mw'])
    with pytest.raises(ValueError):fixed_scaled_bundle(b,3)


def test_pooled_difference_preserves_exposure_weights_and_no_exposure_is_NA():
    fn=np.array([[1.,0.],[1,0],[1,0]])
    fd=np.array([[10.,100.],[10,100],[10,100]])
    an=np.array([[1.,0.],[1,0],[1,0]])
    ad=np.array([[20.,0.],[20,0],[20,0]])
    draws=np.array([[0,1,2],[0,0,0],[2,2,2]])
    result=pooled_contrast(fn,fd,an,ad,draws)
    assert result['mean']==pytest.approx(3/330-3/60)
    z=pooled_contrast(fn,np.zeros_like(fd),an,ad,draws)
    assert z['fixed_mean'] is None and z['mean'] is None and z['low'] is None


def fake_frame(factors):
    rows=[]
    for speed,cid in [(60,'joint_margin_2'),(120,'high120_joint_margin_2')]:
        for factor in factors:
            for seed in [1,3,5]:
                for ev in range(860101,860126):
                    row=dict(point_id=f'original_{speed}_{factor}',task_id=f's{speed}_x{factor}_e{ev}_p{seed}',
                        source_condition=cid,factor=factor,policy_seed=seed,evaluation_seed=ev)
                    row.update({m:1. for m in engine.METRICS})
                    row.update(underlay_active_interference_rate=.05,ul_interference_count=1,
                        ul_active_channel_slots=20,ol_interference_count=0,busy_channel_slots=100,
                        mean_margin=FIXED_KAPPA*factor)
                    rows.append(row)
    return pd.DataFrame(rows)


def test_combination_preserves_reuse_provenance_and_pairs(monkeypatch,tmp_path):
    fresh=fake_frame([2,4]);old=fake_frame([1])
    ctx=dict(root=tmp_path/'new',fixed_parent=dict(root=tmp_path/'old'))
    monkeypatch.setattr(engine.parent,'frame',lambda c:old.copy() if c is ctx['fixed_parent'] else fresh.copy())
    monkeypatch.setattr(engine.prior,'paired_data',lambda c,f:f.copy())
    new,fixed,age=engine.combined_frames(ctx)
    assert len(new)==300 and len(fixed)==len(age)==450
    assert (fixed.record_origin=='reused_lambda1').sum()==150
    assert (fixed.record_origin=='new_lambda2_4').sum()==300
    assert all(str(tmp_path/'old') in x for x in fixed[fixed.factor==1].source_record)
    assert fixed.point_id.nunique()==6


def test_full_report_schema_supports_all_six_points_without_evaluation(monkeypatch,tmp_path):
    fixed=fake_frame([1,2,4]);fixed['speed_kmh']=fixed.source_condition.map({'joint_margin_2':60,'high120_joint_margin_2':120})
    fixed['point_id']=[f'joint_{s}_fixed_x{k}' for s,k in zip(fixed.speed_kmh,fixed.factor)]
    age=fixed.copy();age['goodput_mbps']=.9
    ctx=dict(root=tmp_path,signature='synthetic-report-test',seeds=list(range(860101,860126)),
        config=dict(bootstrap_seed=1,bootstrap_draws=100))
    (tmp_path/'tables').mkdir()
    monkeypatch.setattr(engine.parent,'report',lambda c:None)
    monkeypatch.setattr(engine,'combined_frames',lambda c:(fixed[fixed.factor!=1].copy(),fixed.copy(),age.copy()))
    result=engine.report(ctx)
    summary=pd.read_csv(tmp_path/'tables/comparison_summary.csv')
    assert len(summary)==12 and result['episodes']==300 and result['combined_fixed_records']==450
    stats=pd.read_csv(tmp_path/'tables/plot_statistics_combined.csv')
    assert len(stats)==72 and set(stats.factor)=={1,2,4}
    assert len(pd.read_csv(tmp_path/'tables/paired_episode_deltas.csv'))==450
