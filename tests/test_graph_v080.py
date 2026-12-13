import copy
import math
import numpy as np
import pytest
from app import algorithm_selector as base, graph_problem_features as g, graph_selector_model as m
from app import graph_feature_experiment as e, fleet_schema
from test_dataset_v079 import raw
from test_selector_v076 import rows


def test_scalar_fit_and_posterior_parity():
    data=rows()
    a=base.fit(data,100);b=m.fit(data,100)
    assert a==b
    x=data[0]
    aa,qa,da=base.posterior(a,x['features'],x['stops'],x['vehicles'],42)
    bb,qb,db=m.posterior(b,x['features'],x['stops'],x['vehicles'],42)
    assert qa==qb and da==db
    assert all(np.array_equal(aa[k],bb[k]) for k in aa)
    assert base.choose(a,x['features'],x['stops'],x['vehicles'],42)==m.choose(b,x['features'],x['stops'],x['vehicles'],42)


def test_graph_features_known_two_nodes():
    p=fleet_schema.normalize(raw('pb-8001'))
    x=g.features(p)
    assert tuple(x)==g.GRAPH_FEATURES
    assert x['graph_directed_asymmetry']==pytest.approx(1/3)
    assert x['graph_log_nearest_seconds']==pytest.approx(math.log1p(15))
    assert x['graph_reciprocal_fraction']==1
    assert x['graph_largest_weak_fraction']==1


def test_graph_single_node_and_open_endpoints():
    p=fleet_schema.normalize(raw('pb-8001'))
    for v in p['visits']:v['location']=0
    for v in p['fleet']:v['start_location']=v['end_location']=None
    x=g.features(p)
    assert all(math.isfinite(y) for y in x.values())
    assert x['graph_log_nearest_seconds']==0 and x['graph_endpoint_present']==0


def test_graph_location_permutation():
    p=fleet_schema.normalize(raw('pb-8001'));q=copy.deepcopy(p)
    q['locations'].reverse();q['travel_seconds']=[list(reversed(r)) for r in reversed(q['travel_seconds'])]
    for v in q['visits']:v['location']=1-v['location']
    for v in q['fleet']:
        for k in ('start_location','end_location'):
            if v[k] is not None:v[k]=1-v[k]
    assert g.features(p)==g.features(q)


def test_augmented_model_uses_flag_not_last_feature():
    data=rows()
    for i,r in enumerate(data):r['features'].update({k:float(i+1) for k in g.GRAPH_FEATURES})
    model=m.fit(data,100,base.FEATURES+g.GRAPH_FEATURES)
    assert model['flags']==[0.,1.]
    assert len(model['feature_names'])==19
    x=data[0];d=m.choose(model,x['features'],x['stops'],x['vehicles'],42)
    assert sum(d['selected_caps'].values())==100


def test_fold_group_leakage_guard():
    ids=set('abcde'); groups={i:i for i in ids};folds=[]
    for i,c in enumerate(sorted(ids)):
        remain=sorted(ids-{c});folds.append({'fold':i,'fit_ids':remain[1:],'calibration_dependence_ids':remain[:1],'test_ids':[c]})
    e.validate_folds(folds,ids,groups)
    groups['b']='a'
    with pytest.raises(ValueError,match='group leakage'):e.validate_folds(folds,ids,groups)


def test_group_weighted_metric_and_pair_outcomes():
    a={'normalized_mae':0.,'raw_coverage':1.,'raw_width':.2,'simultaneous_case_coverage':True,'adaptive':[0,10],'uniform':[0,10],'nn_only':[0,10],'oracle35':[0,10],'reason':'test'}
    cases=[a|{'group_id':'x'},a|{'group_id':'x'},a|{'group_id':'y','normalized_mae':.6}]
    s=e.summarize(cases)
    assert s['case_mean_mae']==pytest.approx(.2) and s['group_mean_mae']==pytest.approx(.3)
