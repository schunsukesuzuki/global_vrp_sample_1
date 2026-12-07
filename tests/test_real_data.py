import json, copy
import pytest
from app.problem import load_real_splits, validate_real_splits, verify
from scripts.import_routific import convert, region_of

def raw(name='pb-test',lon=-80):
    return {'name':name,'type':'cvrptw','locations':[{'lat':40,'lng':lon},{'lat':40.1,'lng':lon+.1}], 'vehicles':[dict(start_location=0,end_location=0,shift_start_time=100,shift_end_time=1000,capacity=5)], 'visits':[dict(id='visit-0',location=1,demand=1,duration=30,time_windows=[dict(start=200,end=500)])], 'distances':[[0,60],[65,0]],'minimize_vehicles':True}

def case(name,region):
    p=convert(raw(name,lon=-80 if region=='NA' else 10),region)
    p['provenance'].update(source_url='fixture://'+name,raw_sha256=name,revision='test')
    return p

def splits(): return {'train':[case('a','NA')],'validation':[case('b','NA')],'holdout':[case('c','EU')]}

def test_real_required(tmp_path):
    with pytest.raises(FileNotFoundError,match='No synthetic fallback'): load_real_splits(tmp_path)
    d=tmp_path/'real';d.mkdir(); (d/'dataset.json').write_text(json.dumps({'schema_version':1,'splits':splits()})); assert load_real_splits(tmp_path)['splits']['train'][0]['id']=='a'

def test_disjoint():
    data=splits(); data['validation']=copy.deepcopy(data['train']);
    with pytest.raises(ValueError,match='leakage'): validate_real_splits(data)

def test_no_fake_inputs():
    data=splits(); data['holdout'][0]['data_kind']='synthetic'
    with pytest.raises(ValueError,match='provenance'): validate_real_splits(data)

def test_raw_matrix_and_capacity():
    r=raw(); r['vehicles'][0]['capacity']={'weight':2.5}; r['visits'][0]['demand']={'weight':.25}; p=convert(r,'NA'); assert p['capacity']==250 and p['nodes'][1]['demand']==25; assert p['matrix']==r['distances']; assert verify(p,[[1]])['cost']==125
    r['vehicles'][0]['capacity']=None; r['vehicles'][0]['shift_end_time']=None; p=convert(r,'NA'); assert p['nodes'][1]['demand']==0; assert verify(p,[[1]])['feasible']

def test_unsupported_and_region():
    r=raw(); r['vehicles'][0]['end_location']=None
    p=convert(r,'NA'); assert p['matrix']==[[0,60],[0,0]]; assert p['endpoints']['end'] is None; assert verify(p,[[1]])['cost']==60
    r['vehicles'].append(dict(r['vehicles'][0],shift_start_time=200))
    with pytest.raises(ValueError,match='heterogeneous'): convert(r,'NA')
    assert region_of(raw())=='NA'; assert region_of(raw(lon=10))=='EU'

def test_real_train_and_independent_holdout(tmp_path,monkeypatch):
    from app import harness
    from app.problem import construct
    data={'schema_version':1,'splits':splits()}; seen=[]
    def native(path,payload):
        seen.append((path,payload))
        if path=='/train': return {'backend':'test double'}
        return {'candidates':[construct(payload['problem'])],'backend':'test double'}
    def solve(p,seconds,seed,initial=None):
        r=initial or construct(p,seed=seed);return verify(p,r)|{'routes':r,'elapsed':0.001,'solver':'test double'}
    monkeypatch.setattr(harness,'ROOT',tmp_path)
    monkeypatch.setattr(harness,'audit_dataset',lambda *a,**kw: {'status':'PASS_NECESSARY_CHECKS','cases':[],'note':'Gate stub for orchestration-only test'}); monkeypatch.setattr(harness,'load_real_splits',lambda root:data);monkeypatch.setattr(harness,'native',native);monkeypatch.setattr(harness,'solve',solve)
    cfg=harness.config('123456abcdef','metal',1,1,0,42);harness.run(cfg); f=tmp_path/cfg['run_id']; status=json.loads((f/'status.json').read_text());assert status['phase']=='complete',status
    assert seen[0][0]=='/train' and [p['id'] for p in seen[0][1]['cases']]==['a']; assert any(path=='/predict' and payload['problem']['id']=='c' for path,payload in seen);assert status['holdout'][0]['earli']['feasible']; assert status['holdout'][0]['selected']['cost']==125
