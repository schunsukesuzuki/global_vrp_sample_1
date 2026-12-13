import numpy as np
import pytest
from app import graph_encoder_v082 as e, graph_encoder_v081 as prev, graph_selector_v082 as head
from app import graph_scaling_experiment as ex
from test_graph_v081 import graph
from test_selector_v076 import rows

def synthetic():
    gs=[graph() for _ in range(3)]
    for i,g in enumerate(gs):g['x']=g['x']+i*.1
    return gs,np.arange(30).reshape(3,10)/30,np.arange(48).reshape(3,16)/48,['a','b','b']

def test_diversity_gradient():
    z=np.random.default_rng(42).normal(0,.12,(5,4))
    w=e.group_weights(['a','a','b','c','d'])
    _,g=e.diversity(z,w)
    for idx in np.ndindex(z.shape):
        a=z.copy();b=z.copy();a[idx]+=1e-6;b[idx]-=1e-6
        numeric=(e.diversity(a,w)[0]-e.diversity(b,w)[0])/2e-6
        assert g[idx]==pytest.approx(numeric,abs=1e-7)

def test_regularized_encoder_gradient():
    gs,s,y,groups=synthetic()
    p=e.init(42,10,16,32,16)
    gs=[e.prepare(g,np.zeros(12),np.ones(12)) for g in gs]
    w=e.group_weights(groups)
    _,grad,_=e.loss_grad(p,gs,s,y,w,True)
    for k in p:
        idx=(0,)*p[k].ndim;v=p[k][idx];p[k][idx]=v+1e-6
        a=e.loss_grad(p,gs,s,y,w,True)[0];p[k][idx]=v-1e-6
        b=e.loss_grad(p,gs,s,y,w,True)[0];p[k][idx]=v
        assert grad[k][idx]==pytest.approx((a-b)/2e-6,abs=1e-6)

def test_v081_200_step_parity():
    gs,s,y,groups=synthetic()
    a=prev.fit(gs,s,y,groups,42)
    b=e.fit(gs,s,y,groups,42,12,6,False,steps=201)
    ex.parity(b,a)
    assert '200' in b['checkpoints']

def test_wide_fit_and_control():
    gs,s,y,groups=synthetic()
    a=e.fit(gs,s,y,groups,42,32,16,True,steps=20)
    assert len(e.encode(a,gs[0],'learned'))==16
    assert e.encode(a,gs[0],'learned')!=e.encode(a,gs[0],'random')
    assert np.isfinite(a['history'][-1]['loss'])
    assert a['history'][-1]['loss']<a['history'][0]['loss']

def test_spectrum():
    z=np.array([[-1,-1],[0,0],[1,1]])
    assert e.spectrum(z)['participation_ratio']==pytest.approx(1.)
    assert e.spectrum(z)['pc1_fraction']==pytest.approx(1.)
    assert e.spectrum(np.zeros((3,2)))['participation_ratio']==0

def test_wide_bayesian_head():
    data=rows()
    for i,r in enumerate(data):r['features'].update({k:i/20 for k in e.names(16)})
    m=head.fit(data,100,head.FEATURES+e.names(16))
    assert len(m['feature_names'])==26 and m['flags']==[0.,1.]
    r=data[0];d=head.choose(m,r['features'],r['stops'],r['vehicles'],42)
    assert sum(d['selected_caps'].values())==100
