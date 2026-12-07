"""Fabricated data only: exercise full inventory, failures, proposal and persistence."""
import gzip,json,copy
from app import dataset_profile as dp,journal
from test_preflight import source_case,REV

def case(name,region='NA',**kw):
    return source_case(name=name,region=region,vehicles=kw.pop('vehicles',2),**kw)

def getter(cases,missing=(),extra=()):
    manifest='name,type,num_visits\n'+''.join(f'{r["name"]},{r["type"]},{len(r["visits"])}\n' for r in cases)+''.join(extra)
    blobs={f'{r["type"]}/{r["name"]}.json.gz':gzip.compress(json.dumps(r).encode()) for r in cases if r['name'] not in missing}
    return lambda key: manifest.encode() if key=='manifest.csv' else blobs[key]

def test_full_profile_includes_unsupported_and_proven(tmp_path):
    na=case('pb-8001');eu=case('pb-8002','EU'); impossible=case('pb-8003','EU',demand=4,cap=4,vehicles=1)
    # This case is within original type but unsupported heterogeneous fleet.
    unsupported=case('pb-8004');unsupported['vehicles'][1]['capacity']=12
    outside=case('pb-8005');outside['locations']=[dict(lat=5,lng=100) for _ in outside['locations']]
    root=tmp_path/'artifacts'; data=tmp_path/'data';data.mkdir();(data/'sentinel').write_text('unchanged')
    result=dp.run_profile(root,data,'a'*12,REV,getter=getter([na,eu,impossible,unsupported,outside])); assert result['coverage_complete'];assert result['manifest_rows']==5
    f=dp.profile_dir(root,'a'*12); records=[json.loads(l) for l in (f/'schema_audit.jsonl').read_text().splitlines()]
    assert records[2]['feasibility_status']=='PROVEN_INFEASIBLE';assert records[3]['conversion_status']=='UNSUPPORTED_OR_INVALID';assert records[4]['conversion_status']=='OUTSIDE_CURRENT_SCOPE'
    assert result['selection']['objective_B_candidate_pool']=={'NA':['pb-8001'],'EU':['pb-8002']};assert len(result['selection']['matched_candidate_strata'])==1
    assert (data/'sentinel').read_text()=='unchanged' and not (data/'real/dataset.json').exists()
    assert dp.read(f/'objective_analysis.json')['status']=='PROPOSED_NOT_IMPLEMENTED'
    assert len([e for e in journal.events(root,'a'*12) if e['kind']=='profile_case'])==5
    assert (f/'case_inventory.csv').is_file()

def test_optional_pool_keeps_proven_all_served_impossible(tmp_path):
    a=case('pb-9001',demand=4,cap=5,vehicles=2); b=case('pb-9002','EU',demand=4,cap=5,vehicles=2)
    # Both customers individually fit; force time bound impossible even with two vehicles.
    b['vehicles'][0]['shift_end_time']=120;b['vehicles'][1]['shift_end_time']=120
    r=dp.run_profile(tmp_path/'art',tmp_path/'data','b'*12,REV,getter=getter([a,b]));p=r['selection'];assert p['objective_B_candidate_pool']['EU']==['pb-9002'];assert p['all_served_necessary_checks_pool']['EU']==[]

def test_partial_inventory_and_license_independent(tmp_path):
    r=dp.run_profile(tmp_path/'art',tmp_path/'data','c'*12,REV,getter=getter([case('pb-9011'),case('pb-9012','EU')],missing=['pb-9012']));assert not r['coverage_complete'];assert r['raw_error_rows']==1;assert r['selection']['status']=='PARTIAL_INVENTORY_NOT_READY';assert dp.read(dp.profile_dir(tmp_path/'art','c'*12)/'status.json')['phase']=='partial'

def test_prior_exposure_and_raw_vs_normalized(tmp_path):
    a=case('pb-0251');b=case('pb-9013','EU');a['vehicles']=[dict(x,capacity=None) for x in a['vehicles']]
    r=dp.run_profile(tmp_path/'art',tmp_path/'data','d'*12,REV,getter=getter([a,b]));assert r['normalized_demand_count_mismatches']==['pb-0251'];assert r['selection']['objective_B_candidate_pool']['NA']==[];assert 'pb-0251' in r['selection']['prior_exposure_ids']

def test_interrupted_keeps_evidence(tmp_path):
    folder=dp.profile_dir(tmp_path,'e'*12);folder.mkdir(parents=True);dp.atomic(folder/'status.json',{'done':False,'phase':'profiling','processed_rows':3});(folder/'schema_audit.jsonl').write_text('evidence\n');dp.recover(tmp_path);assert dp.read(folder/'status.json')['phase']=='interrupted';assert (folder/'schema_audit.jsonl').read_text()=='evidence\n';dp.recover(tmp_path);assert len(journal.events(tmp_path,'e'*12))==1

def test_api_profile_lifecycle(tmp_path,monkeypatch):
    import time,io,zipfile
    from fastapi.testclient import TestClient
    from app import main
    original=dp.run_profile
    monkeypatch.setattr(main,'ROOT',tmp_path/'art');monkeypatch.setattr(main,'active',None)
    monkeypatch.setenv('DATA_DIR',str(tmp_path/'data'))
    monkeypatch.setattr(dp,'run_profile',lambda root,data,pid,rev:original(root,data,pid,rev,getter=getter([case('pb-9901'),case('pb-9902','EU')])))
    with TestClient(main.app) as client:
        assert client.post('/profiles',json={'revision':REV}).status_code==422
        response=client.post('/profiles',json={'revision':REV,'accept_noncommercial':True});assert response.status_code==202
        pid=response.json()['profile_id']
        for _ in range(200):
            s=client.get('/profiles/'+pid).json()
            if s['done']:break
            time.sleep(.01)
        assert s['phase']=='complete'; assert client.get('/profiles').json()[0]['profile_id']==pid
        z=zipfile.ZipFile(io.BytesIO(client.get('/profiles/'+pid+'/download').content));assert 'dataset_profile.json' in z.namelist();assert 'development_journal.jsonl' in z.namelist()
        event=next(e for e in client.get('/journal').json()['events'] if e['kind']=='profile_finished')
        assert client.post('/journal/reviews',json={'event_seq':event['seq'],'verdict':'agree','reviewer':'test','rationale':'inspect matched strata'}).status_code==201
