import copy
import pytest
from app import expanded_benchmark as b, fleet_schema, fleet_or
from test_dataset_v079 import raw


def row(cid,old=None):
    return {'case_id':cid,'region':'NA' if old else 'OTHER_OR_MIXED','raw_type':'cvrp','stops':2,'vehicles':2,
            'minimize_vehicles':False,'raw_sha256':cid,'canonical_sha256':cid,'artifact_sha256':cid,
            'fleet_feasibility_status':'FEASIBILITY_UNKNOWN','old_split':old,'category':'OLD_INCLUDED' if old else 'REGION_EXTENSION_REVIEW',
            'reasons':[] if old else ['REGION_OUTSIDE_OLD_SCOPE']}


def report():
    old=[row(f'pb-{i:04}', 'na_train') for i in range(1,13)]
    old += [row('pb-0013','na_validation'),row('pb-0014','eu_holdout')]
    new=[row(f'pb-{i:04}') for i in range(15,29)]
    return {'rows':old+new,'region_extension_candidates':[r['case_id'] for r in new],
            'coarse_similarity_review_groups':[['pb-0001','pb-0002'],['pb-0015','pb-0016']],
            'exact_duplicate_groups':{}}


def test_transitive_groups():
    assert b.group_map(['a','b','c','d'],[['a','b'],['b','c']])=={'a':'a','b':'a','c':'a','d':'d'}


def test_plan_reproducible_and_old_roles():
    r=report();p=b.make_plan(r);q=copy.deepcopy(r);q['rows'].reverse();q['region_extension_candidates'].reverse()
    assert p==b.make_plan(q)
    assert p['new_counts']=={'train':4,'development':10}
    assert p['counts']=={'train':16,'development':11,'eu_exploratory':1}
    assert 'pb-0013' in p['splits']['development'] and 'pb-0014' in p['splits']['eu_exploratory']
    by_id={x['case_id']:x for x in p['rows']}
    assert by_id['pb-0015']['split']==by_id['pb-0016']['split']


def test_nested_group_disjoint():
    p=b.make_plan(report());by_id={r['case_id']:r['group_id'] for r in p['rows']}
    for name,ids in [('cv_v1_train',{r['case_id'] for r in p['rows'] if r['old_split']=='na_train'}),('cv_v2_train',set(p['splits']['train']))]:
        held=[]
        for fold in p[name]:
            blocks=[set(fold[k]) for k in ('fit_ids','calibration_dependence_ids','test_ids')]
            assert set.union(*blocks)==ids
            g=[{by_id[c] for c in block} for block in blocks]
            assert not(g[0]&g[1] or g[0]&g[2] or g[1]&g[2])
            held.extend(fold['test_ids'])
        assert len(held)==len(set(held))==len(ids)


def test_old_partition_conflict_blocks():
    r=report();r['coarse_similarity_review_groups'].append(['pb-0001','pb-0013'])
    with pytest.raises(ValueError,match='immutable old partitions'):b.make_plan(r)


def test_pair_matrix_metrics():
    p=fleet_schema.normalize(raw('pb-0001'));q=copy.deepcopy(p);q['case_id']='pb-0002';q['travel_seconds'][0][1]+=4
    r=b.compare_pair(p,q)
    assert r['matrix']['exact_fraction']==.75
    assert r['matrix']['mean_abs_difference_seconds']==1
    assert r['matrix']['normalized_l1']==pytest.approx(8/64)
    assert r['decision']=='KEEP_SAME_GROUP_CONSERVATIVE'


def test_independent_score_and_proof_guard():
    p=fleet_schema.normalize(raw('pb-0001'));r=row('pb-0001','na_train')
    solution={'instance':'pb-0001','solver':fleet_or.ALGORITHM,'routes':[{'vehicle':0,'start_time':0,'visits':[0,1]}],
              'unserved':[],'meta':{'seed':42,'budget_seconds':5.,'algorithm_seconds':.1}}
    assert b.verified_score(p,solution,r)['vector'][0]==0
    r['fleet_feasibility_status']='PROVEN_INFEASIBLE'
    with pytest.raises(ValueError,match='proof contradiction'):b.verified_score(p,solution,r)
    r['fleet_feasibility_status']='FEASIBILITY_UNKNOWN';solution['unserved']=[0]
    with pytest.raises(ValueError,match='route verification failed'):b.verified_score(p,solution,r)


def test_write_new_refuses_overwrite(tmp_path):
    path=tmp_path/'frozen_dataset_v2.json';b.write_new(path,{'old':True})
    with pytest.raises(FileExistsError):b.write_new(path,{'new':True})
    assert b.de.read(path)=={'old':True}
