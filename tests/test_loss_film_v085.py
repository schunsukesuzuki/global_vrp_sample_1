import numpy as np
import pytest
from app import loss_film_v085 as m, regime_residual_v085 as base
from app import graph_neural_operator_v083 as op, graph_encoder_v081 as enc
from app import operator_experiment as ex
from test_regime_residual_v085 import fixture
from test_graph_v081 import graph

def test_huber_and_weights():
    e=np.array([-2.,-.5,0.,.5,2.])
    v,d=m.loss_terms(e,'huber')
    assert np.allclose(v,[3,.25,0,.25,3])
    assert np.allclose(d,[-2,-1,0,1,2])
    assert np.mean(m.weights(True))==pytest.approx(1)

def test_identity_film():
    g=enc.prepare(graph(),np.zeros(12),np.ones(12));p=op.init(42)
    a=op.forward(p,g,[.25,.5,1])[0]
    p.update(film_gamma=np.zeros((5,16)),film_beta=np.zeros((5,16)))
    assert np.allclose(a,m.forward(p,g,np.eye(5)[2],ex.SPARSE)[0])

@pytest.mark.parametrize('kind',['mse','huber'])
def test_gradient(kind):
    g=enc.prepare(graph(),np.zeros(12),np.ones(12));p=op.init(42)
    p['head']=p['head'][:,-16:,:].copy()
    p.update(film_gamma=np.ones((5,16))*.03,film_beta=np.ones((5,16))*.02)
    cs=np.eye(5)[[0]];y=np.ones((1,4,3,4))*2;w=np.ones(1);alpha=m.weights(True)
    _,grad,_=m.loss_grad(p,[g],cs,y,w,ex.SPARSE,kind,alpha)
    for k in p:
        i=(0,)*p[k].ndim;v=p[k][i]
        p[k][i]=v+1e-6;a=m.loss_grad(p,[g],cs,y,w,ex.SPARSE,kind,alpha)[0]
        p[k][i]=v-1e-6;b=m.loss_grad(p,[g],cs,y,w,ex.SPARSE,kind,alpha)[0]
        p[k][i]=v
        assert grad[k][i]==pytest.approx((a-b)/2e-6,abs=1e-6)

def test_inner_group_split():
    rows,_=fixture();rows.append(rows[0]|{'case_id':'duplicate'})
    t,v=m.split_inner(rows,0)
    assert set(t)|set(v)==set(range(len(rows)))
    assert not ({rows[i]['group_id'] for i in t}&{rows[i]['group_id'] for i in v})
    assert (t,v)==m.split_inner(rows,0)

def test_earliest_tie():
    assert m.choose_step([{'step':0,'validation_mae':.2},{'step':25,'validation_mae':.1},{'step':50,'validation_mae':.1}])==25

def test_weighted_huber_head():
    x=np.ones((5,3,1));y=np.zeros((5,4,3,4));y[-1]=10
    w=np.ones(5)/5
    h=m.head_fit(x,y,w,'huber',m.weights(True))
    assert np.allclose(h,.25,atol=1e-7)

def test_unweighted_control_matches_stage_a():
    rs,gs=fixture();d=m.prepare(rs,gs,ex.SPARSE)
    saved,_=m.train(d,ex.SPARSE,42,'S',(0,2))
    st=base.fit(rs,gs,ex.SPARSE,42,steps=2)
    p,_=m.predict(saved[2],rs,gs,ex.HELD)
    assert np.allclose(p,base.predict(st,rs,gs,ex.HELD)['S'],atol=1e-10)

def test_sparse_selection_no_held_labels():
    rs,gs=fixture();d=m.prepare(rs,gs,ex.SPARSE)
    a,_=m.train(d,ex.SPARSE,42,'W',(0,2))
    for r in rs:
        for q in r['measurements']['3'].values():q['unserved_count']=999
    d=m.prepare(rs,gs,ex.SPARSE);b,_=m.train(d,ex.SPARSE,42,'W',(0,2))
    assert np.array_equal(m.predict(a[2],rs,gs,ex.HELD)[0],m.predict(b[2],rs,gs,ex.HELD)[0])
