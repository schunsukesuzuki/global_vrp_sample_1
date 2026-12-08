import copy
from types import SimpleNamespace
import numpy as np
import pytest
from app import algorithm_selector as sel, portfolio as pf, objective_controls as oc, objective_eval as ev, dataset_profile as dp, fleet_or, fleet_selection as fs
from worker import selector_experiment as se, neural_experiment as ne

zero=lambda v,k,e:np.zeros(len(v))

def synthetic_rows(n=10,cap=10000):
    out=[]
    for i in range(n):
        x=sel.features(oc.fixtures()[i%5],*fleet_or.supported(oc.fixtures()[i%5]));x['log_visits']+=i/10
        r={'case_id':f'p{i}','split':'na_train','status':'VERIFIED','stops':100+i*10,'vehicles':10,'features':x,'measurements':{}}
        for u in sel.LEVELS:
            r['measurements'][str(u)]={}
            for j,a in enumerate(pf.ARMS):
                unserved=max(0,30-j*5-u*3+i%3);used=5;travel=1000+500*(3-j)+20*i-10*u
                r['measurements'][str(u)][a]={'unserved_count':unserved,'used_vehicle_count':used,'total_travel_seconds':travel,'objective_vector':[unserved,used,travel] if x['minimize_vehicles'] else [unserved,travel],'algorithm_seconds':.1+j+u/10,'evaluations':cap*u//4,'stop_reason':'evaluation_cap'}
        out.append(r)
    return out

def test_allocations():
    opts=sel.allocations(10000);assert len(opts)==35;assert pf.allocation(10000) in opts;assert len({tuple(x.values()) for x in opts})==35
    assert all(sum(x.values())==10000 and min(x.values())>=0 for x in opts)
    with pytest.raises(ValueError):sel.allocations(10001)

def test_features_and_lex_order():
    for p in oc.fixtures():
        x=sel.features(p,*fleet_or.supported(p));assert list(x)==list(sel.FEATURES) and np.isfinite(list(x.values())).all()
    assert sel.less(np.array([[0,9999],[1,5],[1,9]]),np.array([[1,1],[1,6],[1,9]])).tolist()==[True,True,False]

def test_posterior_repeatability_and_ood():
    rows=synthetic_rows();m=sel.fit(rows,10000);r=rows[3];a=sel.choose(m,r['features'],r['stops'],r['vehicles'],42);b=sel.choose(m,r['features'],r['stops'],r['vehicles'],42)
    assert a==b and sum(a['selected_caps'].values())==10000 and len(a['posterior_predictions'])==16
    assert a['reason']=='posterior advantage' and a['selected_caps']['neural_topk']==10000
    assert all(np.isfinite(q['objective_quantiles_05_50_95']).all() for q in a['posterior_predictions'].values())
    x=dict(r['features'],log_visits=999.);d=sel.choose(m,x,r['stops'],r['vehicles'],42);assert d['reason']=='out_of_distribution' and d['selected_caps']==pf.allocation(10000)

def test_train_only_and_provisional_rejection():
    r=synthetic_rows();r[0]['split']='na_validation'
    with pytest.raises(ValueError,match='NA Train'):sel.fit(r,10000)
    r[0]['split']='na_train';r[0]['measurements']['1']['unrestricted']['stop_reason']='safety_timeout'
    with pytest.raises(ValueError,match='measurement'):sel.fit(r,10000)

def test_grouped_diagnostics_no_overlap():
    r=synthetic_rows(8);d=sel.grouped_diagnostics(r,10000,42)
    assert d['cases']==8 and all(x['case_id'] not in x['fit_ids'] for x in d['rows']) and 0<=d['marginal_90pct_interval_empirical_coverage']<=1

def test_subset_solver_replay_and_budget(tmp_path):
    p=oc.fixtures()[0];caps=dict(zip(pf.ARMS,[0,0,0,10000]));a,r=pf.allocated_search(p,tmp_path,caps,42,4,zero,zero,0,ne.verify_trace)
    assert set(a)=={'neural_topk'} and r['runner_up'] is None and r['decisive_metric'] is None and r['evaluations']<=10000 and r['objective_vector']==oc.exact(p)['vector']
    assert ev.score(p,dp.read(tmp_path/'recommended_solution.json'))['vector']==r['objective_vector']
    with pytest.raises(ValueError,match='incomplete'):pf.recommend(p,tmp_path,a,caps,tmp_path/'strict')

def test_selector_lifecycle(tmp_path,monkeypatch):
    from worker import graph_backend as gb
    ps=oc.fixtures();train=[{'case_id':f'train{i}','split':'na_train','disposition':'INCLUDED','stops':2} for i in range(8)];val=[{'case_id':f'val{i}','split':'na_validation','disposition':'INCLUDED','stops':2} for i in range(2)];m={'rows':train+val+[{'case_id':'eu','split':'eu_holdout','disposition':'INCLUDED','stops':2}],'manifest_sha256_self':'synthetic'}
    parent={'id':'parent'};md={'imitation_run_id':'bbbbbbbbbbbb'};base=ne.folder(tmp_path,'aaaaaaaaaaaa');base.mkdir(parents=True);dp.atomic(base/'source_imitation_manifest.json',parent)
    monkeypatch.setattr(se.oe,'frozen_checked',lambda root:m)
    monkeypatch.setattr(ne,'model_load',lambda root,rid,m,rollout=False: (None,md if rollout else parent))
    calls=[]
    def load(root,m,r):
        calls.append(r['split']);p=copy.deepcopy(ps[int(r['case_id'][-1])%len(ps)]);p['case_id']=r['case_id'];return p,'synthetic'
    monkeypatch.setattr(ne,'load',load)
    class Pred:
        def __init__(self,p):pass
        def warm(self):pass
        def __call__(self,v,k,e):return zero(v,k,e)
    monkeypatch.setattr(gb,'info',lambda:{'backend':'cpu','checkpoint_format':'test'})
    monkeypatch.setattr(gb,'ranker',lambda:SimpleNamespace(Predictor=Pred))
    monkeypatch.setattr(se.journal,'append',lambda *a,**kw:None)
    sid='111111111111';eid='222222222222';args=(10000,42,4,2000,'aaaaaaaaaaaa')
    se.run(tmp_path,sid,'selector_train','evaluations',*args,None)
    d=ne.folder(tmp_path,sid);st=dp.read(d/'status.json');assert st['phase']=='complete',st.get('error') or st['results'];assert calls==['na_train']*8
    se.run(tmp_path,eid,'selector_validation','evaluations',*args,sid)
    d2=ne.folder(tmp_path,eid);st=dp.read(d2/'status.json');assert st['phase']=='complete',st.get('error') or st['results'];assert calls[-2:]==['na_validation']*2
    assert st['summary']['gate_pass'] and all(x['total_cap']==20000 for x in st['summary']['policies'].values())
    for r in st['results']:
        assert (d2/'cases'/r['case_id']/'decision_before_search.json').exists() and len(r['policies'])==7
    # Frozen selector evidence cannot be silently modified.
    p=d/'selector_model.json';p.write_text(p.read_text()+' ')
    se.run(tmp_path,'333333333333','selector_smoke','evaluations',*args,sid)
    st=dp.read(ne.folder(tmp_path,'333333333333')/'status.json');assert st['phase']=='failed' and 'hash mismatch' in st['error']
