import copy,gzip,json
from app import fleet_schema as f,dataset_profile as dp,journal
from test_preflight import source_case,REV
from test_dataset_profile import getter


def test_heterogeneous_preserves_exact_source():
    raw=source_case(vehicles=2,demand={'weight':2,'volume':3},cap={'weight':5,'volume':8})
    raw['vehicles'][1].update(capacity={'weight':10,'volume':4},shift_start_time=120,start_location=1,end_location=None)
    p,r=f.analyze(raw)
    assert r['fleet_schema_status']=='PRESERVED' and r['heterogeneous_fleet']
    assert f.restore(p)==raw and r['positive_demand_preserved']==2
    assert r['capacity_by_dimension']['named:weight']['total_defined_capacity']=='15'
    assert r['raw_capacity_utilization']==.5
    assert r['fleet_execution_ready'] is False and r['fleet_model_candidate']
    p['fleet'][0]['capacity']['weight']=999
    assert 'vehicles' in f.audit_mapping(raw,p)
    p['travel_seconds'][0][1]=999
    assert 'distances' in f.audit_mapping(raw,p)


def test_no_capacity_does_not_erase_demand():
    raw=source_case(cap=None,demand=12,vehicles=2)
    p,r=f.analyze(raw)
    assert p['visits'][0]['demand']==12 and r['positive_demand_preserved']==2
    assert r['capacity_semantics']=='NO_CAPACITY_DEFINED' and r['raw_capacity_utilization'] is None
    assert not r['fleet_model_candidate'] and not r['fleet_proofs']


def test_scalar_capacity_and_aggregate_proof():
    raw=source_case(vehicles=2,cap=3,demand=4)
    raw['vehicles'][1]['capacity']=4
    _,r=f.analyze(raw)
    assert r['raw_capacity_utilization']==8/7
    assert r['fleet_feasibility_status']=='PROVEN_INFEASIBLE'
    assert {p['kind'] for p in r['fleet_proofs']}=={'aggregate_capacity'}


def test_partial_capacity_no_false_proof():
    raw=source_case(vehicles=2,cap=1,demand=10)
    raw['vehicles'][1]['capacity']=None
    _,r=f.analyze(raw)
    assert r['raw_capacity_utilization'] is None and not r['fleet_proofs']
    assert r['capacity_semantics']=='PARTIALLY_DEFINED'


def test_scalar_and_named_never_conflated():
    raw=source_case(vehicles=2,cap={'kg':1},demand=10)
    _,r=f.analyze(raw)
    assert r['capacity_semantics']=='MIXED_OR_UNMATCHED_DIMENSIONS' and not r['fleet_proofs'] and not r['fleet_model_candidate']


def test_multiple_windows_precedence_and_extensions_preserved():
    raw=source_case(vehicles=2,cap=1,demand=10)
    raw['visits'][0].update(precedence=raw['visits'][1]['id'],time_windows=[{'start':100,'end':200},{'start':300,'end':500}],custom='retain')
    raw['custom_top']={'x':1}
    p,r=f.analyze(raw)
    assert f.restore(p)==raw and r['fleet_schema_status']=='PRESERVED'
    assert r['fleet_feasibility_status']=='NOT_CHECKED_UNMODELED_SEMANTICS' and not r['fleet_proofs']
    assert 'visit.custom' in r['unmodeled_fields'] and not r['fleet_model_candidate']


def test_bad_schema_and_matrix():
    raw=source_case(); raw['distances'][0][1]=-1
    _,r=f.analyze(raw)
    assert r['fleet_schema_status']=='SCHEMA_INVALID' and not r['fleet_execution_ready']


def test_large_scope_and_artifact_and_journal(tmp_path):
    raw=source_case(name='pb-8881',vehicles=2)
    # 201 distinct visits may share a location. Matrix stays indexed by location, not visit.
    raw['visits']=[dict(raw['visits'][0],id=i) for i in range(201)]
    r=dp.run_profile(tmp_path/'art',tmp_path/'data','a'*12,REV,getter=getter([raw]))
    folder=dp.profile_dir(tmp_path/'art','a'*12)
    rec=json.loads((folder/'schema_audit.jsonl').read_text())
    assert rec['conversion_status']=='OUTSIDE_CURRENT_SCOPE' and rec['fleet_schema_status']=='PRESERVED'
    assert r['fleet_v2']['preserved_cases']==1 and r['fleet_v2']['execution_ready_cases']==0
    with gzip.open(folder/rec['fleet_artifact'],'rt') as handle: p=json.load(handle)
    assert f.restore(p)==raw
    assert (folder/'version_comparison.json').is_file() and (folder/'fleet_schema_report.json').is_file()
    ev=next(e for e in journal.events(tmp_path/'art','a'*12) if e['kind']=='profile_case')
    assert ev['payload']['fleet_schema_status']=='PRESERVED'


def test_paired_comparison_requires_exact_hash_and_revision():
    baseline=dp.read(dp.Path(dp.__file__).with_name('profile_baseline.json'))
    old=next(x for x in baseline['rows'] if x['reason']=='heterogeneous fleet')
    rec={'case_id':old['case_id'],'raw_sha256':old['raw_sha256'],'fleet_schema_status':'PRESERVED','heterogeneous_fleet':True}
    x=dp.fleet_summary([rec],baseline['revision'],baseline['manifest_sha256'])
    assert x['paired_raw_hash_count']==x['legacy_heterogeneous_rejections_now_preserved']==1
    assert dp.fleet_summary([rec|{'raw_sha256':'different'}],baseline['revision'],baseline['manifest_sha256'])['paired_raw_hash_count']==0
