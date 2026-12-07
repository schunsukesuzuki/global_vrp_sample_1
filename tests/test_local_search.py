import io,time,zipfile
import pytest
from app import local_search as ls,local_experiment as le,objective_controls as c,objective_eval as ev,journal,dataset_profile as dp,fleet_selection as fs
from test_objective_b import frozen_fixture


def test_exact_and_elimination():
    for p in c.fixtures():
        s=ls.solve(p,'evaluations',1000,42)
        assert ev.score(p,s)['vector']==c.exact(p)['vector']
        le.validate_trace(ev.score(p,s),s,'evaluations',1000)
    p=c.fixtures()[0];s=ls.solve(p,'evaluations',1000,42)
    assert s['meta']['initial_objective']==[0,2,4] and s['meta']['accepted_moves']['route_elimination']==1


def test_count_repeatable_and_cap():
    p=c.fixtures()[0]
    for local in (False,True):
        a=ls.solve(p,'evaluations',13,42,local);b=ls.solve(p,'evaluations',13,42,local)
        assert a['routes']==b['routes'] and a['unserved']==b['unserved']
        assert a['meta']['evaluations']==b['meta']['evaluations']<=13
        le.validate_trace(ev.score(p,a),a,'evaluations',13)


def test_timeout_keeps_valid_solution():
    p=c.fixtures()[0];s=ls.solve(p,'evaluations',10000,42,safety_seconds=0)
    assert s['meta']['stop_reason']=='safety_timeout';assert ev.score(p,s)['vector']==[2,0,0]


def test_invalid_trace_rejected():
    p=c.fixtures()[0];s=ls.solve(p,'evaluations',1000,42);s['meta']['incumbent_trace'][-1]['objective_vector']=[99,1,0]
    with pytest.raises(ValueError):le.validate_trace(ev.score(p,s),s,'evaluations',1000)


def test_wall_oracle():
    for p in c.fixtures():
        s=ls.solve(p,'wall',.5,42);assert ev.score(p,s)['vector']==c.exact(p)['vector']


def test_frozen_na_multiple_seeds(tmp_path,monkeypatch):
    m=frozen_fixture(tmp_path,monkeypatch);before=fs.file_hash(tmp_path/'fleet_selections/frozen_dataset.json')
    le.run(tmp_path,'e'*12,'na_development','evaluations',1000,[42,43]);s=dp.read(le.folder(tmp_path,'e'*12)/'status.json');assert s['phase']=='complete',s
    assert s['summary']['verified_pairs']==10;assert set(s['summary']['by_seed'])=={'42','43'}
    assert {r['case_id'] for r in s['results']}==set(m['splits']['na_train']+m['splits']['na_validation'])
    assert before==fs.file_hash(tmp_path/'fleet_selections/frozen_dataset.json')
    assert not s['config']['holdout_accessed'];assert all('historical_v043' in r for r in s['results'])


def test_api_and_zip(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    monkeypatch.setattr(main,'ROOT',tmp_path);monkeypatch.setattr(main,'active',None)
    with TestClient(main.app) as client:
        for req in ({'scope':'eu_holdout'},{'mode':'evaluations','limit':100.1},{'seeds':[42,42]},{'mode':'wall','limit':181}):assert client.post('/fleet/local/runs',json=req).status_code==422
        r=client.post('/fleet/local/runs',json={'scope':'controlled','mode':'evaluations','limit':1000,'seeds':[42,43]});assert r.status_code==202;rid=r.json()['run_id']
        for _ in range(300):
            s=client.get('/fleet/local/runs/'+rid).json()
            if s['done']:break
            time.sleep(.01)
        assert s['phase']=='complete',s;assert s['summary']['verified_pairs']==10
        z=zipfile.ZipFile(io.BytesIO(client.get('/fleet/local/runs/'+rid+'/download').content));assert 'frozen_local_search.py' in z.namelist();assert 'cases/control-fleet-priority/42/local_search_solution.json' in z.namelist()
        e=next(e for e in journal.events(tmp_path,rid) if e['kind']=='local_finished');assert client.post('/journal/reviews',json={'event_seq':e['seq'],'verdict':'agree','reviewer':'test','rationale':'fixture verified'}).status_code==201


def test_recovery(tmp_path):
    p=le.folder(tmp_path,'f'*12);p.mkdir(parents=True);dp.atomic(p/'status.json',{'done':False,'processed':1,'results':[{'x':1}]});le.recover(tmp_path);assert dp.read(p/'status.json')['phase']=='interrupted'
