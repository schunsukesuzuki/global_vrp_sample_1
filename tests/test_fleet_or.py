import copy,gzip,hashlib,json,time,io,zipfile
import pytest
from app import fleet_schema as fs,fleet_or as fo,fleet_verify as fv,fleet_experiment as fe,dataset_profile as dp,journal
from test_preflight import source_case,REV


def test_heterogeneous_multidim_open_depot_and_asymmetry():
    raw=source_case(vehicles=2,demand={'kg':2,'box':3},cap={'kg':2,'box':3})
    raw['vehicles'][1].update(capacity={'kg':4,'box':3},start_location=2,end_location=None,shift_start_time=120)
    p=fs.normalize(raw);s=fo.solve(p,.5,42);v=fv.verify(p,s)
    assert v['feasible'] and v['all_served'] and v['used_vehicle_count']==2
    assert v['total_travel_seconds']==min(60+65+0,50+50+40) # separate one-stop tours
    assert s['meta']['attempts']>=1


def test_infeasible_all_served_partial_valid():
    raw=source_case(demand=3,cap=3,vehicles=1);p=fs.normalize(raw)
    s=fo.solve(p,.5);v=fv.verify(p,s)
    assert v['feasible'] and v['served_count']==1 and v['unserved_count']==1 and not v['all_served']


def test_empty_distinguished():
    p=fs.normalize(source_case(demand=5,cap=1));s=fo.solve(p,.5);v=fv.verify(p,s)
    assert v['feasible'] and v['served_count']==0 and not v['all_served']


def test_window_waiting_and_multiple_windows_and_end_shift():
    raw=source_case(vehicles=1,cap=10);raw['visits'][0]['time_windows']=[{'start':0,'end':120},{'start':220,'end':240}];raw['vehicles'][0]['shift_end_time']=350
    p=fs.normalize(raw);v=fv.verify(p,{'routes':[{'vehicle':0,'start_time':100,'visits':[0]}],'unserved':[1]})
    assert v['feasible'] and v['routes'][0]['stops'][0]['service_start']==220 and v['routes'][0]['finish_time']==315
    p['fleet'][0]['shift_end_time']=314
    assert 'shift end vehicle 0' in fv.verify(p,{'routes':[{'vehicle':0,'start_time':100,'visits':[0]}],'unserved':[1]})['errors']


def test_verifier_rejects_invalid_coverage_capacity_time_and_vehicle():
    p=fs.normalize(source_case(vehicles=1,cap=1,demand=1));s={'routes':[{'vehicle':0,'start_time':100,'visits':[0,1]}],'unserved':[1]}
    v=fv.verify(p,s);assert not v['feasible'] and any('capacity' in x for x in v['errors']) and any('partition' in x for x in v['errors'])
    s['routes'][0]['start_time']=99;assert not fv.verify(p,s)['feasible']
    s['routes'][0]['vehicle']=99;assert not fv.verify(p,s)['feasible']
    s={'routes':[{'vehicle':0,'start_time':100,'visits':[0]},{'vehicle':0,'start_time':100,'visits':[1]}],'unserved':[]};assert not fv.verify(p,s)['feasible']


def test_no_capacity_preserves_demand():
    p=fs.normalize(source_case(vehicles=2,demand=100,cap=None));s=fo.solve(p,.5);assert fv.verify(p,s)['all_served']


def test_reject_unknown_and_partial_capacity():
    raw=source_case(vehicles=2);raw['vehicles'][1]['capacity']=None
    with pytest.raises(ValueError):fo.solve(fs.normalize(raw),.5)
    raw=source_case();raw['visits'][0]['precedence']='visit-2'
    with pytest.raises(ValueError):fo.solve(fs.normalize(raw),.5)
    raw=source_case();raw['extra']=True
    with pytest.raises(ValueError):fo.solve(fs.normalize(raw),.5)


def test_fixed_candidate_plan():
    rows=fe.plan('all');assert len(rows)==84 and sum(x['region']=='NA' for x in rows)==57 and sum(x['region']=='EU' for x in rows)==27
    assert len(fe.plan('smoke'))==8 and len({(x['region'],x['size_band']) for x in fe.plan('smoke')})==8


def fixture_profile(root,monkeypatch):
    raw=source_case(name='pb-9000',vehicles=2);pid='a'*12;folder=dp.profile_dir(root,pid);(folder/'fleet_cases').mkdir(parents=True)
    p=fs.normalize(raw);p['provenance']={'raw_sha256':'a'*64,'revision':REV};f=folder/'fleet_cases/pb-9000.json.gz';f.write_bytes(gzip.compress(json.dumps(p).encode()))
    row={'case_id':'pb-9000','region':'NA','raw_type':'cvrptw','size_band':'1–49','stops':2,'vehicles':2,'fleet_feasibility_status':'FEASIBILITY_UNKNOWN','raw_sha256':'a'*64,'fleet_source_canonical_sha256':fs.digest(raw),'fleet_artifact_sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
    b={'profile_id':pid,'revision':REV,'manifest_sha256':'test','rows':[row]};monkeypatch.setattr(fe,'baseline',lambda:b)
    dp.atomic(folder/'status.json',{'phase':'complete','done':True});dp.atomic(folder/'dataset_profile.json',{'revision':REV,'coverage_complete':True,'manifest_sha256':'test'})
    return pid,f,row


def test_profile_reuse_and_tamper_detection(tmp_path,monkeypatch):
    pid,f,row=fixture_profile(tmp_path,monkeypatch);assert fe.readiness(tmp_path)['ready'];p,h=fe.load_case(tmp_path,pid,row);assert h==row['fleet_artifact_sha256']
    f.write_bytes(f.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):fe.load_case(tmp_path,pid,row)


def test_api_end_to_end_and_review(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    root=tmp_path/'art';pid,_,_=fixture_profile(root,monkeypatch);monkeypatch.setattr(main,'ROOT',root);monkeypatch.setattr(main,'active',None)
    with TestClient(main.app) as c:
        assert c.get('/fleet/readiness').json()['ready'];assert c.post('/fleet/runs',json={'profile_id':pid}).status_code==422
        res=c.post('/fleet/runs',json={'profile_id':pid,'accept_noncommercial':True,'budget':.5});assert res.status_code==202
        rid=res.json()['run_id']
        for _ in range(200):
            s=c.get('/fleet/runs/'+rid).json()
            if s['done']:break
            time.sleep(.01)
        assert s['phase']=='complete' and s['summary']['verified_all_served']==1
        z=zipfile.ZipFile(io.BytesIO(c.get('/fleet/runs/'+rid+'/download').content));assert 'cases/pb-9000/verification.json' in z.namelist();assert 'frozen_fleet_or.py' in z.namelist()
        event=next(e for e in c.get('/journal').json()['events'] if e['kind']=='fleet_baseline_finished')
        assert c.post('/journal/reviews',json={'event_seq':event['seq'],'verdict':'agree','reviewer':'test','rationale':'verified'}).status_code==201


def test_interrupted_run_retains_results(tmp_path):
    p=fe.folder(tmp_path,'b'*12);p.mkdir(parents=True);dp.atomic(p/'status.json',{'phase':'running','done':False,'processed':1,'results':[{'status':'VERIFIED_PARTIAL'}]});fe.recover(tmp_path)
    assert dp.read(p/'status.json')['phase']=='interrupted';assert len(dp.read(p/'status.json')['results'])==1
