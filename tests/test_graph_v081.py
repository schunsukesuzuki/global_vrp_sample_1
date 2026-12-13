import numpy as np
import pytest
from app import graph_encoder_v081 as e, graph_selector_v081 as h, graph_selector_model as old, fleet_schema
from test_dataset_v079 import raw
from test_selector_v076 import rows

def graph():
    return e.graph_input(fleet_schema.normalize(raw('pb-8001')))

def test_graph_and_embedding():
    g=graph()
    assert g['x'].shape==(2,12)
    assert np.allclose(g['out'].sum(1),1) and np.allclose(g['in'].sum(1),1)
    p=e.init(42,10,16)
    z,_=e.forward(p,e.prepare(g,np.zeros(12),np.ones(12)))
    assert z.shape==(6,) and np.isfinite(z).all()

def test_gradient_finite_difference():
    g=e.prepare(graph(),np.zeros(12),np.ones(12))
    p=e.init(42,10,16)
    s=np.ones((1,10))*.1;y=np.ones((1,16))*.3;w=np.ones(1)
    _,gr=e.loss_grad(p,[g],s,y,w)
    for key in p:
        idx=tuple(0 for _ in p[key].shape)
        orig=p[key][idx];eps=1e-6
        p[key][idx]=orig+eps;a=e.loss_grad(p,[g],s,y,w)[0]
        p[key][idx]=orig-eps;b=e.loss_grad(p,[g],s,y,w)[0]
        p[key][idx]=orig
        assert gr[key][idx]==pytest.approx((a-b)/(2*eps),abs=1e-6)

def test_fit_reproducible():
    gs=[graph() for _ in range(3)]
    s=np.arange(30).reshape(3,10)/30;y=np.arange(48).reshape(3,16)/48
    a=e.fit(gs,s,y,['a','b','b'],42);b=e.fit(gs,s,y,['a','b','b'],42)
    assert a['history']==b['history']
    assert a['history'][-1]['loss']<a['history'][0]['loss']
    assert e.encode(a,gs[0],'learned')==e.encode(b,gs[0],'learned')
    assert e.encode(a,gs[0],'learned')!=e.encode(a,gs[0],'random')

def test_group_weights():
    assert np.allclose(e.group_weights(['a','b','b']),[.5,.25,.25])

def test_single_node():
    p=fleet_schema.normalize(raw('pb-8001'))
    for v in p['visits']:v['location']=0
    g=e.graph_input(p)
    assert g['x'].shape==(1,12) and not g['out'].any() and not g['in'].any()

def test_head_parity_and_latent():
    data=rows()
    assert h.fit(data,100)==old.fit(data,100)
    for i,r in enumerate(data):r['features'].update({k:i/20 for k in e.LATENT_NAMES})
    m=h.fit(data,100,h.FEATURES+e.LATENT_NAMES)
    assert len(m['feature_names'])==16 and m['flags']==[0.,1.]
    r=data[0];d=h.choose(m,r['features'],r['stops'],r['vehicles'],42)
    assert sum(d['selected_caps'].values())==100
