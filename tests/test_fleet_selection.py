import copy,gzip,hashlib,io,json,time,zipfile
import pytest
from app import fleet_selection as sel,fleet_experiment as fe,fleet_schema as fs,dataset_profile as dp,journal
from test_preflight import source_case,REV


def cohort(root,monkeypatch,unsupported=False):
    pid='a'*12;folder=dp.profile_dir(root,pid);(folder/'fleet_cases').mkdir(parents=True)
    rows=[]
    for i in range(8):
        cid=f'pb-{9000+i}';raw=source_case(name=cid,vehicles=2,cap=1,demand=2 if i==0 else 1)
        if unsupported and i==6:raw['visits'][0]['precedence']='visit-2'
        p=fs.normalize(raw);p['provenance']={'raw_sha256':hashlib.sha256(cid.encode()).hexdigest(),'revision':REV};f=folder/'fleet_cases'/f'{cid}.json.gz';f.write_bytes(gzip.compress(json.dumps(p).encode()))
        rows.append({'case_id':cid,'region':'NA' if i<5 else 'EU','raw_type':'cvrptw','size_band':'1–49','stops':2,'vehicles':2,'fleet_feasibility_status':'FEASIBILITY_UNKNOWN','minimize_vehicles':'False','raw_sha256':p['provenance']['raw_sha256'],'fleet_source_canonical_sha256':fs.digest(raw),'fleet_artifact_sha256':sel.file_hash(f)})
    b={'profile_id':pid,'revision':REV,'manifest_sha256':'test','rows':rows};monkeypatch.setattr(fe,'baseline',lambda:b)
    dp.atomic(folder/'status.json',{'phase':'complete','done':True});dp.atomic(folder/'dataset_profile.json',{'revision':REV,'coverage_complete':True,'manifest_sha256':'test'})
    rid='b'*12;fe.run(root,rid,pid,'all',5,42)
    return rid,pid,b


def test_real_metadata_plan():
    p=sel.plan();assert p['counts']=={'na_train':46,'na_validation':11,'eu_holdout':27};assert p==sel.plan();assert len({r['raw_sha256'] for r in p['rows']})==84
    assert all(r['region']=='EU' for r in p['rows'] if r['split']=='eu_holdout');assert all(r['region']=='NA' for r in p['rows'] if r['split']!='eu_holdout')
    assert sum(r['fleet_feasibility_status']=='PROVEN_INFEASIBLE' for r in p['rows'])==14


def test_duplicate_gate(monkeypatch):
    b=copy.deepcopy(fe.baseline());b['rows'][1]['raw_sha256']=b['rows'][0]['raw_sha256'];monkeypatch.setattr(fe,'baseline',lambda:b)
    with pytest.raises(ValueError,match='duplicate'):sel.plan()


def test_freeze_includes_empty_and_excludes_only_unsupported(tmp_path,monkeypatch):
    rid,pid,b=cohort(tmp_path,monkeypatch,True);sid='c'*12;sel.run(tmp_path,sid,rid);s=dp.read(sel.folder(tmp_path,sid)/'status.json');assert s['phase']=='review_required',s
    rows=s['proposal']['rows'];assert rows[0]['or_status']=='VERIFIED_EMPTY' and rows[0]['disposition']=='INCLUDED';assert rows[6]['disposition']=='EXCLUDED_UNSUPPORTED'
    m=sel.freeze(tmp_path,sid,s['proposal_sha256'],'tester','Accept exploratory cohort');assert m==sel.frozen(tmp_path);assert sum(map(len,m['splits'].values()))==7
    assert [p['case_id'] for p in sel.iter_split(tmp_path,'na_train')]==m['splits']['na_train']
    with pytest.raises(ValueError,match='already frozen'):sel.freeze(tmp_path,sid,s['proposal_sha256'],'x','y')
    assert any(e['kind']=='selection_frozen' for e in journal.events(tmp_path,sid))


def test_smoke_and_wrong_budget_rejected(tmp_path,monkeypatch):
    rid,pid,b=cohort(tmp_path,monkeypatch);rid='d'*12;fe.run(tmp_path,rid,pid,'smoke',5,42)
    with pytest.raises(ValueError,match='All candidate'):sel.validate_run(tmp_path,rid)
    rid='e'*12;fe.run(tmp_path,rid,pid,'all',1,42)
    with pytest.raises(ValueError,match='5 seconds'):sel.validate_run(tmp_path,rid)


def test_tamper_block_and_no_freeze(tmp_path,monkeypatch):
    rid,pid,b=cohort(tmp_path,monkeypatch);p=fe.folder(tmp_path,rid)/'cases/pb-9000/solution.json';s=dp.read(p);s['unserved']=[];dp.atomic(p,s)
    sid='c'*12;sel.run(tmp_path,sid,rid);s=dp.read(sel.folder(tmp_path,sid)/'status.json');assert s['phase']=='blocked';assert s['proposal']['rows'][0]['disposition']=='BLOCKED'
    with pytest.raises(ValueError,match='gate'):sel.freeze(tmp_path,sid,s['proposal_sha256'],'x','y')


def test_freeze_refuses_changed_artifact(tmp_path,monkeypatch):
    rid,pid,b=cohort(tmp_path,monkeypatch);sid='c'*12;sel.run(tmp_path,sid,rid);s=dp.read(sel.folder(tmp_path,sid)/'status.json');assert s['phase']=='review_required'
    f=dp.profile_dir(tmp_path,pid)/'fleet_cases/pb-9000.json.gz';f.write_bytes(f.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='input changed'):sel.freeze(tmp_path,sid,s['proposal_sha256'],'x','y')


def test_api_review_freeze_and_download(tmp_path,monkeypatch):
    from app import main
    from fastapi.testclient import TestClient
    rid,pid,b=cohort(tmp_path,monkeypatch);monkeypatch.setattr(main,'ROOT',tmp_path);monkeypatch.setattr(main,'active',None)
    with TestClient(main.app) as c:
        assert c.get('/fleet/selection/sources').json()[0]['eligible']
        assert c.post('/fleet/selection/runs',json={'run_id':rid}).status_code==422
        r=c.post('/fleet/selection/runs',json={'run_id':rid,'accept_noncommercial':True});assert r.status_code==202;sid=r.json()['selection_id']
        for i in range(200):
            s=c.get('/fleet/selection/runs/'+sid).json()
            if s['done']:break
            time.sleep(.01)
        assert s['phase']=='review_required',s
        req={'proposal_sha256':s['proposal_sha256'],'reviewer':'test','rationale':'approved'}
        assert c.post('/fleet/selection/runs/'+sid+'/freeze',json=req).status_code==422
        for i in range(20):
            r=c.post('/fleet/selection/runs/'+sid+'/freeze',json=req|{'acknowledge_exploratory':True})
            if r.status_code!=409:break
            time.sleep(.01)
        assert r.status_code==201,r.text
        z=zipfile.ZipFile(io.BytesIO(c.get('/fleet/selection/runs/'+sid+'/download').content));assert 'frozen_dataset.json' in z.namelist();assert 'assignment_plan.json' in z.namelist();assert 'development_journal.jsonl' in z.namelist()
        assert c.get('/fleet/selection/frozen').json()['manifest']==r.json()


def test_interruption(tmp_path):
    sid='c'*12;p=sel.folder(tmp_path,sid);p.mkdir(parents=True);dp.atomic(p/'status.json',{'done':False,'processed':2,'phase':'running'});sel.recover(tmp_path);assert dp.read(p/'status.json')['phase']=='interrupted';assert len(journal.events(tmp_path,sid))==1
