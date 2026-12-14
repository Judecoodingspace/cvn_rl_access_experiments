import json
from pathlib import Path
import numpy as np
from cvn_rl.experiments.mobility_v3.dyna import MobilityCodec, MobilityDyna
from cvn_rl.experiments.mobility_v3.engine import tasks
from cvn_rl.experiments.dyna_esn_v1.agent import target_max
from cvn_rl.experiments.mobility_v3.protocol import save,load
from cvn_rl.experiments.vt_pu_service_training_v1.environment import service_admission
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import review_masks,busy_posterior

ROOT=Path(__file__).resolve().parents[1]
SPEC=json.loads((ROOT/'revision_round2/review_comments/action_plans/r2c5_mobility/design/experiment_contract_v3_four_methods_20261018.json').read_text(encoding='utf-8'))


def test_matrix_scope():
    rows=tasks()
    assert len(rows)==900 and sum(r['reused'] for r in rows)==150
    assert set(r['method'] for r in rows)==set(SPEC['methods'])
    assert 'independent_ddqn' not in SPEC['methods']


def test_imported_result_resealed(tmp_path):
    ctx=dict(signature='new_release',preflight=True)
    p=tmp_path/'import.json'
    save(ctx,p,dict(content_hash='old_seal',signature='old_release',value=17))
    assert load(ctx,p)['value']==17


def test_age_and_projection():
    codec=MobilityCodec();obs=np.zeros((10,77));obs[:,67:77]=2.;obs[:,54]=np.arange(10)/10
    obs[:,42]=.2;obs[:,56]=1
    z=codec.encode(obs)
    np.testing.assert_allclose(z[:,67:77],2/3/np.sqrt(77))
    pred=codec.project_prediction(np.full((10,77),.6/np.sqrt(77)),obs)*np.sqrt(77)
    assert np.all(pred[:,40:42]==0) and np.all(pred[:,56]==1)
    np.testing.assert_allclose(pred[:,54],obs[:,54])
    assert np.all(pred[:,30:40].sum(1)==1)
    assert np.linalg.norm(z,axis=1).max()<=1


def test_mask_rules_and_no_legacy_cap_threshold():
    codec=MobilityCodec();u=np.zeros((3,77));u[:,42]=1;u[:,10:20]=.8;u[:,20:30]=1;u[:,57:67]=.1
    masks=codec.masks_from_units(u,np.ones((3,10),bool))
    assert masks[:,2::2].any()  # low positive cap may pass service gate.
    u[0,42]=0;u[1,10:20]=.5;u[2,57:67]=0
    masks=codec.masks_from_units(u,np.ones((3,10),bool))
    assert masks[:,0].all() and not masks[0,1:].any() and not masks[1,1::2].any() and not masks[2,2::2].any()


def test_native_gate_equality_boundaries():
    u=np.zeros((10,77));u[:,20:30]=.2;caps=np.full((10,10),.1);bw=np.resize([5.,10.,20.],10)
    _,bits=service_admission(u,caps,bw,49.74780576532864,1,1,1)
    threshold=float(bits[0,0])
    passed,_=service_admission(u,caps,bw,49.74780576532864,1,1,threshold)
    assert passed[0,0]
    failed,_=service_admission(u,caps,bw,49.74780576532864,1,1,np.nextafter(threshold,np.inf))
    assert not failed[0,0]
    masks=np.ones((10,21),bool);theta=np.full(10,.8)
    posterior=float(busy_posterior(theta,np.full(10,10),np.zeros(10),.9,.1)[0])
    cal=dict(sensing_pd=.9,sensing_pfa=.1,ol_busy_posterior_max=posterior)
    assert review_masks(masks,np.ones(10,bool),theta,cal)[0][:,1::2].all()
    cal['ol_busy_posterior_max']=np.nextafter(posterior,-np.inf)
    assert not review_masks(masks,np.ones(10,bool),theta,cal)[0][:,1::2].any()


def test_synthetic_mask_no_true_mask_oracle():
    c=MobilityDyna(1,SPEC['dyna_adapter']['dyna']['settings'])
    pred=np.zeros((2,88));pred[:,42]=1/np.sqrt(77);pred[:,10:20]=.8/np.sqrt(77)
    pred[:,78:88]=1/np.sqrt(77);pred[:,77]=.2
    labels=pred.copy();a=c.codec.masks(pred[:,:77],pred[:,78:88]);b=np.zeros_like(a);b[:,0]=True
    one=c.classify(pred,labels,a);two=c.classify(pred,labels,b)
    np.testing.assert_array_equal(one[3],two[3]);np.testing.assert_array_equal(one[4],two[4])
    assert not np.array_equal(one[2],two[2])
    h=np.ones((2,64));done=np.ones(2)
    before=(c.hq.copy(),c.he.copy())
    np.testing.assert_allclose(c.generated_targets(pred,h,done),pred[:,77])
    np.testing.assert_array_equal(c.hq,before[0]);np.testing.assert_array_equal(c.he,before[1])
    assert c.we.shape==(88,64) and c.ein.shape==(64,98)


def test_target_max_terminal_and_hidden_isolation():
    w=np.array([[1.,0.],[0.,5.]])
    out=target_max(w,np.eye(2),np.ones((2,2),bool),np.array([.1,.2]),np.array([1,0]),.9)
    np.testing.assert_allclose(out,[.1,4.7])
    c=MobilityDyna(1,SPEC['dyna_adapter']['dyna']['settings']);c.eval_mode=True
    obs=np.zeros((10,77));infos=[{'action_mask':np.ones(21,bool)} for _ in range(10)]
    obs[0,0]=1;c.select_actions(obs,infos)
    assert np.any(c.hq[0]) and not np.any(c.hq[1:])
