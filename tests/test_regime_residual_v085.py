import numpy as np
import pytest
from app import regime_residual_v085 as r
from app import operator_experiment as ex
from app import graph_neural_operator_v083 as op, graph_encoder_v081 as enc
from test_graph_v081 import graph
from test_selector_v076 import rows

def fixture():
    rs=[x|{'raw_type':'cvrp' if i<3 else 'vrptw','v3_role':'v2_train','group_id':str(i)} for i,x in enumerate(rows()[:5])]
    return rs,[graph() for _ in rs]

def test_categories_and_regime_design():
    rs,_=fixture();c=r.categories(rs);s=np.ones((5,10))
    assert c.shape==(5,5) and np.all(c.sum(1)==1)
    assert r.design(s,c,(1,2,4),True).shape[-1]==r.design(s,c,(1,2,4),False).shape[-1]+15
    with pytest.raises(ValueError):r.categories([{'raw_type':'unknown'}])

def test_ridge_fits_constant():
    x=np.ones((5,3,1));y=np.ones((5,4,3,4))*2
    h=r.ridge(x,y,np.ones(5)/5)
    assert np.allclose(r.predict_head(x,h),y)

def test_residual_gradient():
    gs=[enc.prepare(graph(),np.zeros(12),np.ones(12))]
    p=op.init(42);p['head']=p['head'][:,-op.WIDTH:,:].copy()
    y=np.ones((1,4,3,4))*.2;w=np.ones(1)
    _,g,_=r.residual_loss_grad(p,gs,y,w,(1,2,4))
    for k in p:
        i=(0,)*p[k].ndim;v=p[k][i]
        p[k][i]=v+1e-6;a=r.residual_loss_grad(p,gs,y,w,(1,2,4))[0]
        p[k][i]=v-1e-6;b=r.residual_loss_grad(p,gs,y,w,(1,2,4))[0]
        p[k][i]=v
        assert g[k][i]==pytest.approx((a-b)/2e-6,abs=1e-6)

def test_sparse_fit_held_label_invariance():
    rs,gs=fixture();a=r.fit(rs,gs,ex.SPARSE,42,steps=2)
    before=r.predict(a,rs,gs,ex.HELD)
    for row in rs:
        for m in row['measurements']['3'].values():m['unserved_count']=999
    b=r.fit(rs,gs,ex.SPARSE,42,steps=2)
    after=r.predict(b,rs,gs,ex.HELD)
    for k in r.CONDITIONS:
        assert before[k].shape==(5,4,1,4)
        assert np.array_equal(before[k],after[k])

def test_evaluation_cannot_fit():
    rs,gs=fixture();rs[0]['v3_role']='new_evaluation'
    with pytest.raises(ValueError,match='fit roles'):r.fit(rs,gs,ex.FULL,42,steps=1)

def test_same_random_learned_readout_at_initialization():
    gs=[enc.prepare(graph(),np.zeros(12),np.ones(12)) for _ in range(3)]
    y=np.ones((3,4,4,4))*.2;w=np.ones(3)/3
    s=r.fit_residual(gs,y,w,ex.FULL,42,steps=0)
    assert np.allclose(s['random_head'],s['learned_head'])

def test_group_balanced_fit_metric():
    rs=[{'group_id':g,'normalized_mae':x,'raw_target_mae':[x]*4,'standardized_mse':x} for g,x in [('a',0),('a',.2),('b',.5)]]
    assert r.metrics(rs)['group_mean_mae']==pytest.approx(.3)
