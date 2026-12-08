import random
from pathlib import Path
import numpy as np
import pytest
from app import neural_features as nf, neural_search as ns, fleet_or, objective_controls as oc, objective_eval as ev
from worker import neural_experiment as ne

def fixture():return oc.fixtures()[0]
def zero(v,k,e):return np.zeros(len(v))

def test_feature_shape_and_permutation():
    p=fixture();ds,cs=fleet_or.supported(p);f=nf.Features(p,ds,cs)
    v,k,e=f.pairs(0,[0,1]);assert v.shape==(2,nf.VDIM) and k.shape==(2,nf.KDIM) and e.shape==(2,nf.EDIM)
    assert np.isfinite(np.concatenate([v,k,e],axis=1)).all()
    for a,b in zip(f.pairs(0,[1,0]),(v,k,e)):np.testing.assert_array_equal(a,b[::-1])

def test_teacher_pair_labels():
    p=fixture();ds,cs=fleet_or.supported(p);f=nf.Features(p,ds,cs);s=fleet_or.solve(p,1,42)
    ex=nf.teacher_examples(f,s,random.Random(42));assert len(ex)==2
    assert all(len(a)==nf.VDIM and len(b)==nf.KDIM and len(c)==nf.EDIM and len(d)==nf.KDIM and len(e)==nf.EDIM for a,b,c,d,e in ex)

@pytest.mark.parametrize('arm',ns.ARMS)
def test_exact_constraints_and_count(arm):
    for p in oc.fixtures():
        ds,cs=fleet_or.supported(p);s=ns.solve(p,ds,cs,arm,'evaluations',100,42,1,zero if arm=='neural_topk' else None);sc=ev.score(p,s);ne.verify_trace(s,sc)
        assert s['meta']['evaluations']<=100
        assert sc['verification']['feasible']

def test_topk_full_width_matches_unrestricted():
    p=fixture();ds,cs=fleet_or.supported(p);a=ns.solve(p,ds,cs,'unrestricted','evaluations',10000);b=ns.solve(p,ds,cs,'neural_topk','evaluations',10000,topk=2,predict=zero)
    assert ev.score(p,a)['vector']==ev.score(p,b)['vector']

def test_neural_nonfinite_rejected():
    p=fixture();ds,cs=fleet_or.supported(p)
    with pytest.raises(ValueError,match='invalid ranking'):ns.solve(p,ds,cs,'neural_topk','evaluations',100,topk=1,predict=lambda *x:np.full(2,np.nan))

def test_capacity_pruning():
    p=oc.fixtures()[-1];ds,cs=fleet_or.supported(p);s=ns.solve(p,ds,cs,'unrestricted','evaluations',100)
    assert s['meta']['evaluations']==0 and s['meta']['capacity_pruned_vehicle_candidates']>0

def test_train_val_split_only():
    m={'rows':[{'case_id':s,'split':s,'disposition':'INCLUDED','stops':1} for s in ('na_train','na_validation','eu_holdout')]}
    assert [r['case_id'] for r in ne.rows_for(m,'train')]==['na_train'];assert [r['case_id'] for r in ne.rows_for(m,'smoke')]==['na_validation']
    with pytest.raises(ValueError):ne.rows_for(m,'eu_holdout')
    with pytest.raises(ValueError):ne.load(Path('.'),m,m['rows'][-1])

def test_comparison_three_arms_count(tmp_path):
    p=fixture();r=ne.compare_case(p,tmp_path,'evaluations',10000,42,1,zero,0)
    assert r['status']=='VERIFIED' and set(r['arms'])==set(ns.ARMS)
    assert ne.summarize([r])['gate_pass']
    assert len(list(tmp_path.glob('*_verification.json')))==3

def test_checkpoint_tree_changes(tmp_path):
    p=tmp_path/'x';p.write_text('abc');a=ne.hash_tree(tmp_path);p.write_text('abd');assert a!=ne.hash_tree(tmp_path)

def test_real_flax_fit_and_orbax(tmp_path):
    pytest.importorskip('flax');pytest.importorskip('optax');ocp=pytest.importorskip('orbax.checkpoint')
    from worker import neural_ranker as nr
    p=fixture();ds,cs=fleet_or.supported(p);f=nf.Features(p,ds,cs);ex=nf.teacher_examples(f,fleet_or.solve(p,1,42),random.Random(42));params,opt,h=nr.train(ex,3,42);pred=nr.Predictor(params);a=pred(*f.pairs(0,[0,1]));assert a.shape==(2,) and np.isfinite(a).all() and len(h)>0
    ck=ocp.PyTreeCheckpointer();ck.save(str(tmp_path/'checkpoint'),{'params':params,'optimizer':opt});restored=ck.restore(str(tmp_path/'checkpoint'));np.testing.assert_allclose(a,nr.Predictor(restored['params'])(*f.pairs(0,[0,1])))
