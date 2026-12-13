import copy
import pytest
from app import dataset_v3 as v
from app import expanded_benchmark as eb

def row(i,old=False):
    cid=f'pb-{i:04}'
    return {'case_id':cid,'region':'NA','raw_type':'cvrp' if old else 'vrp','stops':2,'vehicles':2 if old else 1,
            'minimize_vehicles':False,'raw_sha256':cid,'canonical_sha256':cid,'artifact_sha256':cid,
            'fleet_feasibility_status':'FEASIBILITY_UNKNOWN','fleet_schema_status':'PRESERVED',
            'or_adapter_supported':True,'fleet_features':{},'category':'OLD_INCLUDED' if old else 'CONTRACT_EXTENSION_REVIEW'}

def fixture():
    rows=[row(i,i<=15) for i in range(1,36)]
    old=[{k:r[k] for k in v.FIELDS}|{'split':'train' if i<13 else 'development' if i<14 else 'eu_exploratory','group_id':r['case_id']}
         for i,r in enumerate(rows[:15],1)]
    ids=[r['case_id'] for r in old if r['split']=='train']
    folds=eb.cv_plan(ids,{c:c for c in ids},'synthetic')
    return {'rows':rows,'coarse_similarity_review_groups':[],'exact_duplicate_groups':{}},{'plan':{'rows':old,'group_links':[],'cv_v2_train':folds}}

def test_nested_and_reserved():
    r,m=fixture();p=v.make_plan(r,m,[])
    assert len(p['candidate_ids'])==20
    assert len(p['new_evaluation_ids'])==4
    for f in p['folds']:
        s=f['nested_fit_ids']
        assert set(s['v2_only'])<set(s['half_new_groups'])<set(s['all_new_groups'])
        assert not set(s['all_new_groups'])&set(p['new_evaluation_ids'])
        assert s['v2_only']==sorted(f['fit_ids'])
        assert not set(s['all_new_groups'])&(set(f['test_ids'])|set(f['calibration_dependence_ids']))

def test_determinism():
    r,m=fixture();p=v.make_plan(r,m,[])
    r['rows'].reverse()
    assert v.make_plan(r,m,[])==p

def test_preserve_source_semantics():
    r=row(20)
    assert not v.rejection(r)
    r['fleet_features']={'precedence':True,'multiple_windows':True}
    assert set(v.rejection(r))=={'PRECEDENCE','MULTIPLE_WINDOWS_DEFERRED'}
    r['or_adapter_supported']=False
    assert 'OR_ADAPTER_REJECTED' in v.rejection(r)

def test_new_link_to_old_holdout_excluded():
    r,m=fixture()
    p=v.make_plan(r,m,[['pb-0013','pb-0016']])
    assert 'LINKED_TO_FROZEN_DEVELOPMENT_OR_EU' in p['excluded']['pb-0016']

def test_linked_to_old_fit_only():
    r,m=fixture()
    p=v.make_plan(r,m,[['pb-0001','pb-0016']])
    for f in p['folds']:
        included='pb-0016' in f['nested_fit_ids']['all_new_groups']
        assert included==('pb-0001' in f['fit_ids'])

def test_old_group_merge_blocks():
    r,m=fixture()
    with pytest.raises(ValueError,match='merges frozen v2 groups'):
        v.make_plan(r,m,[['pb-0001','pb-0002']])

def test_old_role_merge_blocks():
    r,m=fixture()
    with pytest.raises(ValueError,match='crosses frozen v2 roles'):
        v.make_plan(r,m,[['pb-0001','pb-0013']])

def test_structure_signature():
    p={'locations':[{'lat':0,'lng':0}],'visits':[{'id':'a','location':0,'duration':0}],
       'fleet':[{'id':'a','capacity':2}],'source_objective':{'minimize_vehicles':False},'source_extras':{},'travel_seconds':[[0]]}
    q=copy.deepcopy(p);q['visits'][0]['id']='b';q['travel_seconds']=[[1]]
    assert v.structure_signature(p)==v.structure_signature(q)
    q['fleet'][0]['capacity']=3
    assert v.structure_signature(p)!=v.structure_signature(q)


def test_linkage_review_transitive_and_sources():
    r,m=fixture()
    r['coarse_similarity_review_groups']=[['pb-0001','pb-0016']]
    result=v.linkage_inventory(r,m,[['pb-0016','pb-0002']])
    assert len(result)==1
    c=result[0]
    assert c['members']==['pb-0001','pb-0002','pb-0016']
    assert c['old_groups']==['pb-0001','pb-0002']
    assert not c['cross_role']
    assert {s for e in c['edges'] for s in e['sources']}=={'coarse_similarity','index_aligned_structure'}
    assert c['cross_fold_partitions']

def test_linkage_review_cross_role():
    r,m=fixture()
    c=v.linkage_inventory(r,m,[['pb-0001','pb-0013']])[0]
    assert c['cross_role']
    assert c['old_roles']==['development','train']

def test_linkage_review_no_conflict():
    r,m=fixture()
    assert v.linkage_inventory(r,m,[['pb-0001','pb-0016']])==[]


def test_reviewed_same_role_merge_repairs_inner_partition():
    r,m=fixture()
    # Use a pair that is in the same outer test fold; force an inner fit/calibration split.
    pair=m['plan']['cv_v2_train'][0]['test_ids'][:2]
    assert len(pair)==2
    for fold in m['plan']['cv_v2_train'][1:]:
        if not set(pair)&set(fold['test_ids']):
            a,b=pair
            fold['fit_ids']=sorted((set(fold['fit_ids'])-{b})|{a})
            fold['calibration_dependence_ids']=sorted((set(fold['calibration_dependence_ids'])-{a})|{b})
    p=v.make_plan(r,m,[pair],[{'members':pair}])
    by={r['case_id']:r for r in p['rows']}
    assert by[pair[0]]['v3_group_id']==by[pair[1]]['v3_group_id']
    assert any(f['moved_fit_to_calibration'] for f in p['folds'])
    for f,old in zip(p['folds'],m['plan']['cv_v2_train']):
        assert f['test_ids']==old['test_ids']
        assert set(f['fit_ids'])<=set(old['fit_ids'])
        assert set(f['nested_fit_ids']['v2_only'])==set(f['fit_ids'])
        groups=lambda ids:{by[c]['v3_group_id'] for c in ids}
        assert not groups(f['fit_ids'])&groups(f['calibration_dependence_ids']+f['test_ids'])

def test_reviewed_merge_cross_outer_test_still_blocks():
    r,m=fixture()
    a=m['plan']['cv_v2_train'][0]['test_ids'][0]
    b=m['plan']['cv_v2_train'][1]['test_ids'][0]
    with pytest.raises(ValueError,match='crosses outer test'):
        v.make_plan(r,m,[[a,b]],[{'members':[a,b]}])
