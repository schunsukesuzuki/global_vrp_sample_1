import numpy as np
import pytest
from app import graph_neural_operator_v083 as o, operator_experiment as ex
from app import graph_encoder_v081 as g
from test_graph_v081 import graph
from test_selector_v076 import rows

def fixture():
    graphs=[graph() for _ in range(5)]
    for i,x in enumerate(graphs):x['x']=x['x']+i*.1
    data=rows()[:5]
    x=np.array([ex.scalar(r) for r in data])
    y=np.array([ex.target(r,(1,2,4)) for r in data])
    return graphs,x,y,['a','b','c','d','e']

def test_budget_domain():
    assert o.budget_features([.25,.625,1]).shape==(3,2)
    for b in ([0],[1.1],[np.nan],[]):
        with pytest.raises(ValueError):o.budget_features(b)

def test_query_field_shape():
    p=o.init(42);gs=g.prepare(graph(),np.zeros(12),np.ones(12))
    z,_=o.forward(p,gs,[.25,.75,1])
    assert z.shape==(3,o.WIDTH)
    assert not np.allclose(z[0],z[1])
    assert np.allclose(z[1],o.forward(p,gs,[.75])[0][0])

def test_operator_gradient():
    gs=g.prepare(graph(),np.zeros(12),np.ones(12))
    p=o.init(42);s=np.ones((1,10))*.1;y=np.ones((1,4,3,4))*.2
    b=[.25,.5,1];w=np.ones(1)
    _,grad,_=o.loss_grad(p,[gs],s,y,w,b)
    for k in p:
        idx=(0,)*p[k].ndim;v=p[k][idx];p[k][idx]=v+1e-6
        a=o.loss_grad(p,[gs],s,y,w,b)[0];p[k][idx]=v-1e-6
        c=o.loss_grad(p,[gs],s,y,w,b)[0];p[k][idx]=v
        assert grad[k][idx]==pytest.approx((a-c)/2e-6,abs=1e-6)

def test_sparse_fit_and_interpolation():
    gs,x,y,groups=fixture()
    state=o.fit_encoder(gs,x,y,groups,[.25,.5,1],42,steps=5)
    assert state['history'][-1]['loss']<state['history'][0]['loss']
    for kind in ex.CONDITIONS.values():
        m=o.fit_head(state,gs,x,y,[.25,.5,1],kind)
        d,q,dist=o.posterior(state,m,gs[0],x[0],[.75],100,8,42)
        assert len(d)==4 and np.isfinite(dist)
        assert all(v.shape==(o.DRAWS,2) for v in d.values())
        assert all(np.all((v[:,0]>=0)&(v[:,0]<=100)) for v in d.values())
        assert all(np.all(v[0]<=v[1]) and np.all(v[1]<=v[2]) for v in q.values())

def test_full_budget_decision():
    gs,x,y,groups=fixture()
    state=o.fit_encoder(gs,x,y,groups,[.25,.5,1],42,steps=2)
    m=o.fit_head(state,gs,x,y,[.25,.5,1],'graph_random')
    d,q,dist=o.posterior(state,m,gs[0],x[0],[.25,.5,.75,1],100,8,42)
    caps,reason=o.choose(m,d,x[0],dist,100)
    assert sum(caps.values())==100
    assert all(c%25==0 for c in caps.values())

def test_held_budget_not_in_target():
    r=rows()[0]
    y=ex.target(r,ex.SPARSE)
    for a in r['measurements']['3'].values():a['unserved_count']=99
    assert ex.target(r,ex.SPARSE)==y

def test_single_node_graph():
    p=o.init(42)
    z,_=o.forward(p,o.scalar_graph(np.ones(10)),[.75])
    assert z.shape==(1,o.WIDTH) and np.isfinite(z).all()
