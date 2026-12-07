import pytest
from app.problem import demo,verify,construct,validate
from app.harness import exact_small
from app.providers import parse_proposal
from scripts.import_routific import convert

def test_valid_and_constraints():
    p=demo('NA',1,10); r=construct(p); assert verify(p,r)['feasible']; assert verify(p,r)['cost']>0
    assert not verify(p,r[:-1])['feasible']; assert not verify(p,r+r[:1])['feasible']; assert not verify(p,[[0]])['feasible']
    assert not verify(p,[[True]])['feasible']; assert not verify(p,[[1.0]])['feasible']
    p['capacity']=1
    with pytest.raises(AssertionError): validate(p)
def test_time_window_and_capacity():
    p=demo('EU',3,8); r=construct(p); p['nodes'][r[0][0]]['late']=0; assert 'time window' in verify(p,r)['errors']
    p=demo('EU',4,8); assert 'capacity' in verify(p,[list(range(1,9))])['errors']
def test_exact():
    p=demo('NA',7,4); ref=exact_small(p); assert ref['feasible']; assert ref['cost']<=verify(p,construct(p))['cost']
def test_parse():
    assert parse_proposal('{"name":"test","reason":"x","code":"def generate(problem, seed): return []"}')['name']=='test'
    with pytest.raises(ValueError): parse_proposal('{"name":"a","reason":"b","code":"x=1"}')
def test_import():
    raw={'name':'test','locations':[{'lat':40,'lng':-80},{'lat':40.1,'lng':-80.1}], 'vehicles':[dict(start_location=0,end_location=0,shift_start_time=100,shift_end_time=1000,capacity=5)],'visits':[dict(location=1,demand=1,duration=30,time_windows=[dict(start=200,end=500)])],'distances':[[0,60],[65,0]]}
    p=convert(raw,'NA'); assert p['nodes'][1]['early']==100; assert verify(p,[[1]])['cost']==125

def test_pyvrp_adapter():
    pytest.importorskip('pyvrp'); from app.solver import solve
    p=demo('NA',42,8); base=solve(p,.3,42); assert base['feasible']; warm=solve(p,.3,42,construct(p)); assert warm['feasible']; assert warm['cost']>=exact_small(demo('NA',1,3))['cost'] or warm['cost']>0

def test_harness_integration_without_external_solver(tmp_path,monkeypatch):
    from app import harness
    import json
    # Fake solver for orchestration only: real feasibility checker remains active.
    def fake_solve(p,seconds,seed,initial=None):
        r=initial or construct(p,seed=seed)
        return verify(p,r)|{'elapsed':0.001,'solver':'test double','routes':r}
    monkeypatch.setattr(harness,'ROOT',tmp_path)
    monkeypatch.setattr(harness,'audit_dataset',lambda *a,**kw: {'status':'PASS_NECESSARY_CHECKS','cases':[],'note':'Gate stub for orchestration-only test'})
    monkeypatch.setattr(harness,'solve',fake_solve)
    def fixture(region,seed):
        p=demo(region,seed,4); p['provenance']={'test_fixture':True}; return p
    monkeypatch.setattr(harness,'load_real_splits',lambda root: {'splits':{'train':[fixture('NA',1)],'validation':[fixture('NA',2)],'holdout':[fixture('EU',3)]}})
    cfg=harness.config('012345abcdef','demo',1,1,0,42)
    harness.run(cfg)
    folder=tmp_path/cfg['run_id']; status=json.loads((folder/'status.json').read_text())
    assert status['done'] and status['phase']=='complete',status
    assert len(status['history'])==2 and status['holdout'][0]['selected']['feasible']
    assert (folder/'iteration_001/algorithm.diff').is_file()
    assert (folder/'iteration_001/requirement_checks.json').is_file()
    assert (folder/'eu_0.png').is_file() and (folder/'eu_0_routes.geojson').is_file()
    assert (folder/'aiops.json').is_file()
