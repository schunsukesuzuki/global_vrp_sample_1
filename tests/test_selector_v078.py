import numpy as np
import pytest
from app import selector_sequential as s, algorithm_selector as sel, portfolio as pf, selector_dependence as dep
from test_selector_v076 import rows


def test_weights_update():
    obj={k:np.array([[0,10],[100,10]]) for k in dep.KEYS}
    obs={pf.ARMS[0]:{'units':1,'vector':[0,10]}}
    assert s.weights(obj,obs,100,True)[0]>.99
    assert np.all(s.weights(obj,obs,100,False)==.5)


def test_restart_and_continuation_cost():
    obs={pf.ARMS[0]:{'units':1,'stop_reason':'evaluation_limit'},pf.ARMS[1]:{'units':1,'stop_reason':'search_exhausted'}}
    assert (pf.ARMS[0],2,2) in list(s.actions(obs,2,'restart'))
    assert (pf.ARMS[0],2,1) in list(s.actions(obs,2,'ideal_continuation'))
    assert not any(a==pf.ARMS[1] for a,u,c in s.actions(obs,2,'restart'))
    assert not any(a==pf.ARMS[0] for a,u,c in s.actions(obs,1,'restart'))


def test_policy_lex_priority():
    obj={k:np.array([[5,1],[5,1]]) for k in dep.KEYS};obj[pf.ARMS[1],1]=np.array([[4,1000],[4,1000]])
    a,ess,_=s.next_action(obj,{},[5,100],100,1,'restart',True)
    assert a['arm']==pf.ARMS[1] and ess==2


def test_reveal_budget_and_incumbent():
    obj={k:np.array([[0,1],[0,1]]) for k in dep.KEYS}
    for mode in s.MODES:
        calls=[]
        def reveal(a,u):
            calls.append((a,u));return {'objective_vector':[len(calls),10],'stop_reason':'evaluation_limit','evaluations':25*u,'algorithm_seconds':1.}
        r=s.simulate(obj,reveal,100,mode,True)
        assert r['objective']==[1,10] and r['spent_units']<=4 and len(calls)==len(r['history'])
        assert calls[:2]==[(a,1) for a in s.PROBE]
        if mode=='restart':assert sum(u for a,u in calls)==r['spent_units'] and r['stored_restart_evaluations']<=100
        else:assert r['stored_restart_evaluations'] is None


def test_no_future_information():
    obj={k:np.array([[0,1],[0,1]]) for k in dep.KEYS}
    obs={a:{'units':1,'vector':[5,10],'stop_reason':'evaluation_limit'} for a in s.PROBE}
    a=s.next_action(obj,obs,[5,10],100,2,'restart',True)
    assert a==s.next_action(obj,obs,[5,10],100,2,'restart',True)
    assert set(a[0])=={'arm','units','cost_units','expected_lex_gains_per_unit','p_improve'}


def test_nested_experiment(monkeypatch):
    monkeypatch.setattr(sel,'DRAWS',64); data=rows(); r=s.experiment(data,100)
    held=[]
    for f in r['folds']:
        a,b,c=map(set,(f['fit_ids'],f['dependence_ids'],f['test_ids']));assert not(a&b or a&c or b&c);held+=f['test_ids']
    assert len(held)==len(set(held))==20
    for c in r['cases']:
        for mode in s.MODES:
            for p in s.POLICIES:
                x=c[mode][p];assert x['spent_units']<=4
                if mode=='restart':assert x['stored_restart_evaluations']<=100
    data[0]['split']='na_validation'
    with pytest.raises(ValueError,match='NA Train'):s.experiment(data,100)
