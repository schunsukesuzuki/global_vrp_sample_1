import numpy as np
from app import neural_features as nf, neural_search as ns, fleet_or, objective_controls as oc, objective_eval as ev

def test_graph_mask_and_dynamic_features():
    p=oc.fixtures()[0];ds,cs=fleet_or.supported(p);f=nf.Features(p,ds,cs)
    v,k,e=f.pairs(1,[0,1]);assert v.shape==(2,117)
    assert v[0].reshape(9,13)[:,-1].sum()==2
    v2,k2,e2=f.pairs(1,[0,1],[ds[0],{}],[[0],[]],[2,0]);np.testing.assert_array_equal(v,v2)
    assert e2[0,8]>e[0,8] and e2[0,-1]==1
    np.testing.assert_array_equal(e2[1],e[1])

def test_route_elimination_oracle_shared():
    for p in oc.fixtures():
        ds,cs=fleet_or.supported(p)
        for arm in ns.ARMS:
            s=ns.solve(p,ds,cs,arm,'evaluations',10000,42,4,lambda v,k,e:np.zeros(len(v)))
            assert ev.score(p,s)['vector']==oc.exact(p)['vector']

def test_dynamic_predictor_sees_state():
    p=oc.fixtures()[0];ds,cs=fleet_or.supported(p);seen=[]
    def pred(v,k,e):seen.append(e.copy());return np.zeros(len(v))
    ns.solve(p,ds,cs,'neural_topk','evaluations',10000,42,4,pred)
    assert any(np.any(x[:,-1]==1) for x in seen)
