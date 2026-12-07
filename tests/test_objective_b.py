import io,time,zipfile
import pytest
from app import objective_controls as controls,objective_eval as ev,objective_solver as solver,objective_experiment as oe,fleet_selection as fs,dataset_profile as dp,journal,fleet_or
from test_fleet_selection import cohort


def frozen_fixture(root,monkeypatch):
    rid,pid,b=cohort(root,monkeypatch);sid='c'*12;fs.run(root,sid,rid);s=dp.read(fs.folder(root,sid)/'status.json')
    return fs.freeze(root,sid,s['proposal_sha256'],'test','fixture only')


def test_controlled_oracle_and_priority():
    expected=[[0,1,102],[0,4],[0,2,4],[1,1,2],[2,0,0]]
    for p,want in zip(controls.fixtures(),expected):
        assert controls.exact(p)['vector']==want
        assert ev.score(p,solver.solve(p,.5))['vector']==want
    p=controls.fixtures()[0];assert ev.score(p,fleet_or.solve(p,.5))['vector']==[0,2,4]


def test_invalid_route_not_scored():
    p=controls.fixtures()[0];s=solver.solve(p,.5);s['unserved']=[0]
    with pytest.raises(ValueError,match='verification failed'):ev.score(p,s)


def test_no_flag_same_search():
    p=controls.fixtures()[1];a=fleet_or.solve(p,.5);b=solver.solve(p,.5)
    assert a['routes']==b['routes'] and a['unserved']==b['unserved'];assert a['meta']['insertion_trials']==b['meta']['insertion_trials']


def test_real_pair_frozen_na_only(tmp_path,monkeypatch):
    m=frozen_fixture(tmp_path,monkeypatch);assert oe.readiness(tmp_path)['ready'];before=fs.file_hash(tmp_path/'fleet_selections/frozen_dataset.json')
    rid='d'*12;oe.run(tmp_path,rid,'na_development',.5,42);p=oe.folder(tmp_path,rid);s=dp.read(p/'status.json');assert s['phase']=='complete',s
    assert s['summary']['verified_pairs']==5;assert {r['case_id'] for r in s['results']}==set(m['splits']['na_train']+m['splits']['na_validation']);assert all('historical_baseline' in r for r in s['results'])
    assert fs.file_hash(tmp_path/'fleet_selections/frozen_dataset.json')==before
    assert not s['config']['holdout_accessed'];assert all(r['status']=='VERIFIED_PAIR' for r in s['results'])


def test_changed_historical_evidence_blocks(tmp_path,monkeypatch):
    m=frozen_fixture(tmp_path,monkeypatch);row=oe.rows_for(m,'na_validation')[0]
    p=tmp_path/'fleet_runs'/m['source_run_id']/'cases'/row['case_id']/'solution.json';p.write_text(p.read_text()+' ')
    rid='d'*12;oe.run(tmp_path,rid,'na_validation',.5,42);s=dp.read(oe.folder(tmp_path,rid)/'status.json');assert s['phase']=='blocked';assert any('historical evidence hash mismatch' in r.get('error','') for r in s['results'])


def test_no_holdout_scope_or_missing_freeze(tmp_path):
    assert not oe.readiness(tmp_path)['ready']
    with pytest.raises(ValueError):oe.rows_for({},'eu_holdout')


def test_controlled_api_zip_and_review(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    monkeypatch.setattr(main,'ROOT',tmp_path);monkeypatch.setattr(main,'active',None)
    with TestClient(main.app) as c:
        assert c.post('/fleet/objective/runs',json={'scope':'eu_holdout'}).status_code==422
        assert c.post('/fleet/objective/runs',json={'scope':'na_validation','accept_noncommercial':True}).status_code==422
        res=c.post('/fleet/objective/runs',json={'scope':'controlled','budget':.5});assert res.status_code==202;rid=res.json()['run_id']
        for _ in range(200):
            s=c.get('/fleet/objective/runs/'+rid).json()
            if s['done']:break
            time.sleep(.01)
        assert s['phase']=='complete',s;assert s['summary']['verified_pairs']==5
        assert s['summary']['groups']['all']['comparison_counts']=={'IMPROVED':1,'TIED':4}
        z=zipfile.ZipFile(io.BytesIO(c.get('/fleet/objective/runs/'+rid+'/download').content));assert 'frozen_objective_solver.py' in z.namelist() and 'cases/control-fleet-priority/synthetic_input.json' in z.namelist()
        event=next(e for e in journal.events(tmp_path,rid) if e['kind']=='objective_finished');assert c.post('/journal/reviews',json={'event_seq':event['seq'],'verdict':'agree','reviewer':'test','rationale':'verified'}).status_code==201


def test_recovery(tmp_path):
    p=oe.folder(tmp_path,'b'*12);p.mkdir(parents=True);dp.atomic(p/'status.json',{'done':False,'processed':1,'results':[{'x':1}]});oe.recover(tmp_path);s=dp.read(p/'status.json');assert s['phase']=='interrupted' and s['results']==[{'x':1}]
