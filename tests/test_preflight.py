"""Fabricated fixtures ONLY. Validate mathematical guarantees and blocked orchestration."""
import copy, gzip, hashlib, itertools, json, random, subprocess, sys
from pathlib import Path
import pytest
from app.preflight import audit_case,audit_dataset,assignment_bound,feasibility,schema_errors
from app.problem import verify,construct,demo
from app import harness,journal
from scripts.import_routific import convert,REPO

REV='a'*40

def source_case(name='pb-1001',region='NA',demand=1,cap=5,flag=False,vehicles=1,shift=900):
    lon=-80 if region=='NA' else 10
    v=dict(id='veh-0',start_location=0,end_location=0,shift_start_time=100,shift_end_time=100+shift,capacity=cap)
    return dict(name=name,type='cvrptw',locations=[dict(lat=40,lng=lon),dict(lat=40.1,lng=lon+.1),dict(lat=40.2,lng=lon+.2)],vehicles=[dict(v,id=f'veh-{i}') for i in range(vehicles)],visits=[dict(id=f'visit-{i}',location=i,demand=demand,duration=30,time_windows=[],precedence=None) for i in (1,2)],distances=[[0,60,50],[65,0,40],[50,40,0]],minimize_vehicles=flag)

def cache(raw_dir,raw,region,rev=REV):
    raw_dir.mkdir(parents=True,exist_ok=True); blob=gzip.compress(json.dumps(raw).encode(),mtime=0); h=hashlib.sha256(blob).hexdigest(); (raw_dir/f'{h}.json.gz').write_bytes(blob)
    p=convert(raw,region); p['provenance'].update(raw_sha256=h,revision=rev,source_url=f'{REPO}/blob/{rev}/datasets/public-benchmark/{raw["type"]}/{raw["name"]}.json.gz'); return p

def dataset(tmp_path,blocked=False):
    raw_dir=tmp_path/'data'/'real'/'raw'
    data=dict(schema_version=1,revision=REV,attribution='fabricated unit-test fixture',splits={k:[cache(raw_dir,source_case(name,region,demand=4 if blocked and k=='train' else 1),region)] for k,name,region in [('train','pb-1001','NA'),('validation','pb-1002','NA'),('holdout','pb-1003','EU')]})
    (raw_dir.parent/'dataset.json').write_text(json.dumps(data));return data,raw_dir

def test_assignment_exact_random():
    rng=random.Random(12)
    for n in range(2,7):
        for _ in range(10):
            m=[[0 if i==j else rng.randrange(0,100) for j in range(n)] for i in range(n)]
            expected=min(sum(m[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n)) if all(i!=p[i] for i in range(n)))
            assert assignment_bound(m)==expected

def test_capacity_and_shift_proofs(tmp_path):
    p=cache(tmp_path,source_case(demand=4),'NA');r=audit_case(p,'train',tmp_path)
    assert r['status']=='PROVEN_INFEASIBLE' and r['source']['status']=='SOURCE_REPLAY_PASS'
    assert r['feasibility']['bounds']['capacity_min_vehicles']==2
    p=cache(tmp_path,source_case(name='pb-1004',shift=100),'NA'); f=feasibility(p)
    assert f['status']=='PROVEN_INFEASIBLE' and 'FLEET_TIME_LOWER_BOUND' in {x['code'] for x in f['proofs']}

def test_nonmetric_relaxation_is_sound(tmp_path):
    raw=source_case(shift=250);raw['distances']=[[0,10,1000],[1000,0,10],[10,1000,0]]
    p=cache(tmp_path,raw,'NA'); assert verify(p,[[1,2]])['feasible']; assert not feasibility(p)['proofs']

def test_no_false_proofs_on_constructed_feasible():
    for i in range(20):
        p=demo('NA',i,5);r=construct(p)
        if verify(p,r)['feasible']: assert feasibility(p)['status']=='FEASIBILITY_UNKNOWN'

def test_unknown_not_certified(tmp_path):
    p=cache(tmp_path,source_case(),'NA');r=audit_case(p,'train',tmp_path)
    assert r['allow_optimization'] and r['status']=='FEASIBILITY_UNKNOWN'
    assert r['source']['status']=='SOURCE_REPLAY_PASS'

def test_objective_requires_ack(tmp_path):
    p=cache(tmp_path,source_case(flag=True),'NA'); r=audit_case(p,'train',tmp_path)
    assert 'OBJECTIVE_MISMATCH' in r['blockers']; assert not r['allow_optimization']
    r=audit_case(p,'train',tmp_path,True);assert r['allow_optimization'] and r['warnings']

def test_ack_cannot_override_math(tmp_path):
    p=cache(tmp_path,source_case(flag=True,demand=4),'NA');assert not audit_case(p,'train',tmp_path,True)['allow_optimization']

def test_schema_and_raw_tamper(tmp_path):
    p=cache(tmp_path,source_case(),'NA')
    bad=copy.deepcopy(p);bad['matrix'][0].pop();assert audit_case(bad,'train',tmp_path)['status']=='SCHEMA_INVALID'
    for k,v in [('vehicles',2),('horizon',901),('original_minimize_vehicles',True)]:
        bad=copy.deepcopy(p);bad[k]=v
        if k=='horizon': bad['nodes'][0]['late']=v
        assert audit_case(bad,'train',tmp_path,True)['source']['status']=='SEMANTIC_MISMATCH'
    bad=copy.deepcopy(p);bad['matrix'][0][1]+=1;assert audit_case(bad,'train',tmp_path)['source']['status']=='SEMANTIC_MISMATCH'
    path=tmp_path/f"{p['provenance']['raw_sha256']}.json.gz";path.write_bytes(b'invalid');assert audit_case(p,'train',tmp_path)['source']['status']=='SEMANTIC_MISMATCH'
    path.unlink();assert audit_case(p,'train',tmp_path)['source']['status']=='SOURCE_UNVERIFIED'

def test_split_leakage_and_region(tmp_path):
    data,raw=dataset(tmp_path);assert audit_dataset(data,raw)['status']=='PASS_NECESSARY_CHECKS'
    data['splits']['validation']=data['splits']['train']; r=audit_dataset(data,raw);assert r['status']=='BLOCKED' and 'DATA_LEAKAGE' in r['cases'][1]['blockers']
    assert audit_dataset(None,raw)['status']=='BLOCKED'

def test_bad_provenance(tmp_path):
    p=cache(tmp_path,source_case(),'NA');p['provenance']='not object';assert not audit_case(p,'train',tmp_path)['allow_optimization']

def test_blocked_run_no_solver_or_worker(tmp_path,monkeypatch):
    data,_=dataset(tmp_path,True);monkeypatch.setenv('DATA_DIR',str(tmp_path/'data'));monkeypatch.setattr(harness,'ROOT',tmp_path/'artifacts')
    def forbidden(*a,**k): pytest.fail('optimizer/worker invoked on blocked data')
    for k in ('solve','native','chat','sandbox_candidate'): monkeypatch.setattr(harness,k,forbidden)
    rid='abc123abc123'; harness.run(harness.config(rid,'metal',1,1,0,42))
    folder=harness.ROOT/rid;status=json.loads((folder/'status.json').read_text()); assert status['phase']=='preflight_blocked' and status['done'] and status['history']==[]
    assert (folder/'gate0_inputs.json').is_file();assert not (folder/'training.json').exists()
    rows=journal.events(harness.ROOT,rid);assert [x['kind'] for x in rows].count('preflight_case')==3;assert rows[-1]['payload']['optimization_started'] is False

def test_audit_only_pass_and_actual_gate_integration(tmp_path,monkeypatch):
    data,_=dataset(tmp_path);monkeypatch.setenv('DATA_DIR',str(tmp_path/'data'));monkeypatch.setattr(harness,'ROOT',tmp_path/'artifacts')
    calls=[]
    def fake_solve(p,seconds,seed,initial=None):
        calls.append(p['id']);r=initial or construct(p);return verify(p,r)|{'routes':r,'elapsed':0.001}
    monkeypatch.setattr(harness,'solve',fake_solve)
    rid='abc123abc124';harness.run(harness.config(rid,'audit',1,1,0,42));assert not calls
    assert harness.read(harness.ROOT/rid/'status.json')['phase']=='preflight_complete'
    rid='abc123abc125';harness.run(harness.config(rid,'demo',1,1,0,42));s=harness.read(harness.ROOT/rid/'status.json');assert s['phase']=='complete',s;assert calls;assert s['preflight']['status']=='PASS_NECESSARY_CHECKS'

def test_local_import_exclusion_and_cache(tmp_path,monkeypatch):
    from scripts import import_routific
    repo=tmp_path/'repo';base=repo/'datasets/public-benchmark';(base/'cvrptw').mkdir(parents=True)
    rows=[]
    for i,region,d in [(1,'NA',4),(2,'NA',1),(3,'NA',1),(4,'EU',1)]:
        name=f'pb-{i:04}';raw=source_case(name,region,demand=d)
        (base/'cvrptw'/f'{name}.json.gz').write_bytes(gzip.compress(json.dumps(raw).encode(),mtime=0));rows.append(f'{name},cvrptw,2')
    (base/'manifest.csv').write_text('name,type,num_visits\n'+'\n'.join(rows)+'\n')
    subprocess.run(['git','init','-q',str(repo)],check=True);subprocess.run(['git','-C',str(repo),'add','.'],check=True);subprocess.run(['git','-C',str(repo),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','fixture'],check=True)
    out=tmp_path/'out';monkeypatch.setattr(sys,'argv',['import_routific',str(repo),'--out',str(out),'--accept-noncommercial','--train','1','--validation','1','--holdout','1','--exclude-proven-infeasible']);import_routific.main()
    data=json.loads((out/'dataset.json').read_text());assert data['splits']['train'][0]['id']=='pb-0002';assert data['skip_counts']['PROVEN_INFEASIBLE']==1
    assert audit_dataset(data,out/'raw')['status']=='PASS_NECESSARY_CHECKS';assert 'PROVEN_INFEASIBLE' in (out/data['import_audit']).read_text();assert len(list((out/'raw').glob('*.json.gz')))==4
