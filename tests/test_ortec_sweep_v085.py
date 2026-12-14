"""A.2c CPU-only synthetic tests. Native MLX smoke is a separate required gate."""
import copy
import numpy as np
import pytest
from app import ortec_sweep_v085 as sw, dataset_expansion as de, expanded_benchmark as eb
from worker import ortec_sweep_v085 as cli, neural_experiment as ne

def sample():
    src={'customers':3,'vehicles_header':5,'capacity':10,
         'coords':np.array([[3907,7843],[4000,7000],[5000,6000],[6000,7000]]),
         'demand':np.array([0,5,6,4]),'service':np.array([0,2,3,1]),
         'windows':np.array([[0,40],[4,20],[10,25],[0,30]]),
         'matrix':np.array([[0,3,8,5],[4,0,2,3],[6,5,0,4],[5,3,4,0]])}
    p=sw.ad.adapt(src,'ortec:synthetic');ds,cs=sw.ad.quantities(src,p)
    return src,p,ds,cs

def fake(v,k,e):
    return np.arange(len(v),dtype=float)

def test_feature_parity_and_no_coordinate_mutation():
    _,p,ds,cs=sample();before=de.digest(p)
    f=sw.PlanarFeatures(p,ds,cs)
    # Synthetic parity fixture only: identical numeric axes, not a geographic conversion.
    q=copy.deepcopy(p);q['locations']=[{'lat':x['x'],'lng':x['y']} for x in p['locations']]
    g=sw.nf.Features(q,ds,cs)
    assert np.array_equal(f.xy,g.xy)
    ks=list(range(len(cs)));loads=[{} for _ in ks];routes=[[] for _ in ks];costs=[0]*len(ks)
    routes[0]=[1];loads[0]=ds[1];costs[0]=14
    for i in range(len(ds)):
        assert np.array_equal(f.heuristic(i,ks),g.heuristic(i,ks))
        assert all(np.array_equal(a,b) for a,b in zip(f.pairs(i,ks,loads,routes,costs),g.pairs(i,ks,loads,routes,costs)))
    assert de.digest(p)==before
    assert cli.input_check(p,ds,cs)=={'visits':3,'vehicles':5,'sampled_visits':3}

def test_private_solver_binding():
    s,p,ds,cs=sample();original=sw.ns.Features
    f=sw.planar_solver()
    assert f.__code__ is sw.ns.solve.__code__ and f.__globals__['Features'] is sw.PlanarFeatures
    assert f.__globals__ is not sw.ns.solve.__globals__ and sw.ns.Features is original
    r=f(p,ds,cs,'neural_topk','evaluations',100,sw.SEED,sw.TOPK,fake)
    met,_=sw.checked_measurement(s,p,r,'neural_topk',100,ne.verify_trace)
    assert met['served_count']>0 and met['evaluations']<=100
    assert sw.ns.Features is original

@pytest.mark.parametrize('field,value',[('coordinate_system','geographic'),('schema_version','other')])
def test_wrong_coordinate_contract(field,value):
    _,p,ds,cs=sample();p[field]=value
    with pytest.raises(ValueError,match='planar task'):sw.PlanarFeatures(p,ds,cs)

@pytest.mark.parametrize('kind',['seed','count','timeout','trace','route','objective'])
def test_measurement_rejects_drift(kind):
    s,p,ds,cs=sample()
    r=sw.planar_solver()(p,ds,cs,'unrestricted','evaluations',100,sw.SEED,sw.TOPK)
    if kind=='seed':r['meta']['seed']=99
    elif kind=='count':r['meta']['evaluations']=101
    elif kind=='timeout':r['meta']['stop_reason']='safety_timeout'
    elif kind=='trace':r['meta']['incumbent_trace'][-1]['evaluations']=-1
    elif kind=='route':r['unserved'].append(r['routes'][0]['visits'][0])
    else:r['meta']['objective_vector']=[0,-1]
    with pytest.raises(ValueError):sw.checked_measurement(s,p,r,'unrestricted',100,ne.verify_trace)

@pytest.mark.parametrize('tamper',[False,True])
def test_full_level_evidence(tmp_path,tamper):
    s,p,ds,cs=sample();d=tmp_path/'budget_1';pc=cli.CountedPredictor(fake);ic=cli.CountedPredictor(fake)
    met,hs=sw.search_level(s,p,ds,cs,d,100,0,pc,ic,ne.verify_trace)
    assert pc.calls>0 and ic.calls>0 and len(hs)==11
    x=sw.sel.features(p,ds,cs)
    row={'case_id':p['case_id'],'role':'external_train','external_group_id':'g','customers':3,
         'vehicles_header':5,'raw_sha256':'synthetic'}
    r={'case_id':p['case_id'],'status':'VERIFIED','split':'external_train','v4_role':'external_train',
       'group_id':'g','task':sw.ad.TASK,'raw_type':'cvrptw','stops':3,'vehicles':5,
       'raw_sha256':'synthetic','artifact_sha256':de.digest(p),'features':x,
       'measurements':{'1':met},'evidence_sha256':{'1':hs}}
    if tamper:
        (d/'unrestricted_solution.json').write_text('{}')
        with pytest.raises(ValueError,match='hash drift'):sw.validate_case(tmp_path,row,r,s,p,x,ne.verify_trace,{'1':100})
    else:
        assert sw.validate_case(tmp_path,row,r,s,p,x,ne.verify_trace,{'1':100})==r
        r['split']='external_evaluation'
        with pytest.raises(ValueError,match='case identity'):sw.validate_case(tmp_path,row,r,s,p,x,ne.verify_trace,{'1':100})

def test_smoke_selection_excludes_evaluation():
    rows=[{'case_id':str(i),'role':'external_train','customers':i} for i in (8,2,6,4,10)]
    rows.append({'case_id':'holdout','role':'external_evaluation','customers':100})
    assert [r['case_id'] for r in sw.smoke_rows(rows)]==['2','6','10']
    assert sw.smoke_rows(rows)==sw.smoke_rows(list(reversed(rows)))

def test_frozen_wrong_hash(tmp_path):
    p=tmp_path/'frozen_dataset_v4.json';eb.write_new(p,{})
    with pytest.raises(ValueError,match='v4 file hash'):sw.frozen(p)

def test_native_ranker_nonfinite_rejected():
    predictor=cli.CountedPredictor(lambda v,k,e:np.full(len(v),np.nan))
    with pytest.raises(ValueError,match='ranker output'):
        predictor(np.zeros((2,1)),np.zeros((2,1)),np.zeros((2,1)))
    assert predictor.calls==0
