from copy import deepcopy
import numpy as np
import pytest
from cvn_rl.experiments.vt_pu_current_figures_v1.core import protected_bundle,summarize
from cvn_rl.experiments.vt_pu_current_figures_v1.engine import CONFIG,tasks,ROOT
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import calibrated_bundle
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json,digest


def test_fixed_matrix_and_retained_policy_scope():
    c=read_json(CONFIG);ctx=dict(config=c,seeds=c['evaluation_seeds'])
    rows=tasks(ctx)
    assert len(rows)==1125 and len({r['task_id'] for r in rows})==1125
    assert len({r['point_id'] for r in rows})==15
    assert c['policy_source'].startswith('retained Reference-trained T_service_3200b')
    assert sorted({r['factor'] for r in rows})==[1,2,4]
    assert all('margin_' not in r['point_id'] for r in rows)


@pytest.fixture
def bundle():
    e=read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json')
    e=world_entry(e,dict(speed_kmh=60,changes={}))
    b=generate(e,3301,30,10,'unit-current-figures')
    p=dict(age_bin_edges_ms=[100,200],age_margins=[12.,38.,38.],p_max_mw=1.)
    p['parameter_hash']=digest(p)
    return b,p


def test_factor_one_is_exact_current_calibration(bundle):
    b,p=bundle;a,am=calibrated_bundle(b,p);c,cm=protected_bundle(b,p,1)
    assert a.physical_hash()==c.physical_hash() and a.spec_hash==c.spec_hash
    np.testing.assert_array_equal(am,cm)


@pytest.mark.parametrize('factor',[2,4])
def test_extra_multiplier_never_relaxes_cap_and_preserves_truth(bundle,factor):
    b,p=bundle;old=b.physical_hash();base,_=protected_bundle(b,p,1);more,margins=protected_bundle(b,p,factor)
    assert b.physical_hash()==old and (more.arrays['cap_mw']<=base.arrays['cap_mw']).all()
    for k in b.arrays:
        if k not in ['cap_mw','power_cap']:np.testing.assert_array_equal(b.arrays[k],more.arrays[k])
    np.testing.assert_array_equal(margins,np.full(b.slots,12*factor))


def test_recompute_before_pmax_clipping_and_no_true_gain_input(bundle):
    b,p=bundle;b=deepcopy(b);b.arrays['gain_pu_estimated'][:]=1e-12;b.arrays['cap_mw'][:]=1
    c,_=protected_bundle(b,p,2)
    assert np.all(c.arrays['cap_mw']==1)  # Not capped power divided by two.
    other=deepcopy(b);other.arrays['gain_pu_true']*=1000
    d,_=protected_bundle(other,p,2);np.testing.assert_array_equal(c.arrays['cap_mw'],d.arrays['cap_mw'])
    with pytest.raises(ValueError):protected_bundle(b,p,.5)


def test_macro_statistics_keep_whole_policy_rows():
    values=np.array([[1.,3.],[4.,6.],[8.,10.]])
    draws=np.array([[0,0,0],[1,1,1],[2,2,2],[0,1,2]])
    r=summarize(values,draws)
    assert r['mean']==pytest.approx(16/3) and r['low']<=r['mean']<=r['high']
    values[0,0]=np.nan;assert summarize(values,draws)['mean'] is None


def test_pooled_UL_risk_uses_exposures_and_zero_is_NA():
    draws=np.array([[0,1,2],[0,0,0],[2,2,2]])
    num=np.array([[1.,0.],[0,0],[1,0]]);den=np.array([[10.,0.],[0,0],[20.,0.]])
    r=summarize(np.zeros_like(num),draws,num,den)
    assert r['mean']==pytest.approx(2/30)
    assert summarize(np.zeros_like(num),draws,np.zeros_like(num),np.zeros_like(den))['mean'] is None
