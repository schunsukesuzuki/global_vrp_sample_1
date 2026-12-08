import pytest
import numpy as np
from app import portfolio as pf, objective_controls as oc, objective_eval as ev, dataset_profile as dp, rollout_teacher as rt
from worker import neural_experiment as ne

zero=lambda v,k,e:np.zeros(len(v))

def test_allocation_exact_and_deterministic():
    assert pf.allocation(101)==dict(zip(pf.ARMS,[26,25,25,25]))
    for cap in (100,10000,1000000,1000001):assert sum(pf.allocation(cap).values())==cap
    for cap in (0,3,100.1):
        with pytest.raises(ValueError):pf.allocation(cap)

def test_full_selection_and_ties(tmp_path):
    p=rt.coverage_fixture();r=ne.compare_case(p,tmp_path,'evaluations',10000,42,4,zero,0,imitation=zero)
    x=pf.recommend(p,tmp_path,r['arms'],{a:10000 for a in pf.ARMS},tmp_path/'full')
    assert x['objective_vector']==min(a['objective_vector'] for a in r['arms'].values())
    assert x['selected_arm']==next(a for a in pf.ARMS if r['arms'][a]['objective_vector']==x['objective_vector'])
    assert x['total_cap']==40000 and x['evaluations']==sum(a['evaluations'] for a in r['arms'].values())
    assert ev.score(p,dp.read(tmp_path/'full'/'recommended_solution.json'))['vector']==x['objective_vector']
    assert (tmp_path/'full'/'recommendation.json').exists()

def test_shared_count_and_oracle(tmp_path):
    for i,p in enumerate(oc.fixtures()):
        arms,x=pf.shared_search(p,tmp_path/str(i),10001,42,4,zero,zero,i,ne.verify_trace)
        assert x['total_cap']==10001 and x['evaluations']<=10001
        assert x['objective_vector']==oc.exact(p)['vector']
        assert all(arms[a]['evaluations']<=pf.allocation(10001)[a] for a in pf.ARMS)
        assert x['status']=='VERIFIED'

def test_tampered_replay_and_missing_arm_fail_closed(tmp_path):
    p=rt.coverage_fixture();r=ne.compare_case(p,tmp_path,'evaluations',10000,42,4,zero,0,imitation=zero);caps={a:10000 for a in pf.ARMS}
    with pytest.raises(ValueError,match='incomplete'):
        pf.recommend(p,tmp_path,{a:r['arms'][a] for a in pf.ARMS[:-1]},caps,tmp_path/'bad')
    arms=r['arms'];arms['unrestricted']['objective_vector']=[0,-1]
    with pytest.raises(ValueError,match='evidence mismatch'):pf.recommend(p,tmp_path,arms,caps,tmp_path/'bad')
    assert not (tmp_path/'bad'/'recommended_solution.json').exists()

def test_budget_mismatch_and_provisional(tmp_path):
    p=rt.coverage_fixture();r=ne.compare_case(p,tmp_path,'evaluations',10000,42,4,zero,0,imitation=zero);caps={a:10000 for a in pf.ARMS}
    with pytest.raises(ValueError,match='budget mismatch'):pf.recommend(p,tmp_path,r['arms'],caps|{'unrestricted':9999},tmp_path/'bad')
    # Simulate a timeout in a candidate: feasible but incomplete protocol.
    sol=dp.read(tmp_path/'unrestricted_solution.json');sol['meta']['stop_reason']='safety_timeout';dp.atomic(tmp_path/'unrestricted_solution.json',sol)
    r['arms']['unrestricted']['stop_reason']='safety_timeout'
    x=pf.recommend(p,tmp_path,r['arms'],caps,tmp_path/'full');assert x['status']=='PROVISIONAL'
    assert not pf.summarize([r|{'portfolio_full':x,'portfolio_shared':x}])['gate_pass']

def test_summary_and_validation_only(tmp_path):
    p=rt.coverage_fixture();r=ne.compare_case(p,tmp_path,'evaluations',10000,42,4,zero,0,imitation=zero)
    r['portfolio_full']=pf.recommend(p,tmp_path,r['arms'],{a:10000 for a in pf.ARMS},tmp_path/'full')
    _,r['portfolio_shared']=pf.shared_search(p,tmp_path/'shared',10000,42,4,zero,zero,0,ne.verify_trace)
    s=pf.summarize([r]);assert s['gate_pass'] and s['portfolio_full']['total_cap']==40000 and s['portfolio_shared']['total_cap']==10000
    assert all('REGRESSED' not in d for d in s['portfolio_full']['vs_standalone'].values())
    m={'rows':[{'case_id':s,'split':s,'disposition':'INCLUDED','stops':1} for s in ('na_train','na_validation','eu_holdout')]}
    assert [r['case_id'] for r in ne.rows_for(m,'portfolio_validation')]==['na_validation']
