"""Synthetic regressions; no licensed ORTEC data required."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
from app import ortec_adapter_v085 as ad, ortec_review_v085 as rev, ortec_dataset_v085 as cli
from app import graph_encoder_v081 as enc, dataset_expansion as de, expanded_benchmark as eb

def sample():
    return {'customers':2,'vehicles_header':2,'capacity':10,
            'coords':np.array([[3907,7843],[4000,7000],[5000,6000]]),
            'demand':np.array([0,5,6]),'service':np.array([0,2,3]),
            'windows':np.array([[0,30],[4,20],[10,20]]),
            'matrix':np.array([[0,3,8],[4,0,2],[6,5,0]])}

def solution():
    return {'instance':'example','solver':ad.fleet_or.ALGORITHM,
            'routes':[{'vehicle':0,'start_time':0,'visits':[0]},
                      {'vehicle':1,'start_time':0,'visits':[1]}],
            'unserved':[],'meta':{'seed':ad.SEED,'budget_seconds':ad.SECONDS,'algorithm_seconds':.1}}

def test_mapping_and_replay():
    s=sample();p=ad.adapt(s,'example')
    assert p['locations'][0]=={'x':3907,'y':7843}
    assert p['visits'][0]['id']==2 and p['visits'][0]['location']==1
    assert p['travel_seconds']==s['matrix'].tolist()
    assert ad.qualification(s,p,solution())['objective_vector']==[0,21]
    with pytest.raises(ValueError):ad.fleet_or.supported(p)

@pytest.mark.parametrize('field',['matrix','coordinate','window','fleet'])
def test_mapping_drift(field):
    s=sample();p=ad.adapt(s,'example')
    if field=='matrix':p['travel_seconds'][0][1]+=1
    elif field=='coordinate':p['locations'][0]['x']+=1
    elif field=='window':p['visits'][0]['time_windows'][0]['end']+=1
    else:p['fleet'][0]['capacity']+=1
    with pytest.raises(ValueError):ad.verify_mapping(s,p,'example')

@pytest.mark.parametrize('kind',['capacity','duplicate','depot','window','partition','vehicle'])
def test_replay_rejects(kind):
    s=sample();sol=solution()
    if kind=='capacity':sol['routes']=[{'vehicle':0,'start_time':0,'visits':[0,1]}]
    elif kind=='duplicate':sol['routes'][1]['visits']=[0]
    elif kind=='depot':s['windows'][0,1]=12
    elif kind=='window':s['windows'][1]=[0,2]
    elif kind=='partition':sol['unserved']=[0]
    else:sol['routes'][1]['vehicle']=0
    with pytest.raises(ValueError):ad.source_replay(s,sol,'example')

def test_partial_and_empty():
    s=sample();p=ad.adapt(s,'example');sol=solution()
    sol['routes']=sol['routes'][:1];sol['unserved']=[1]
    assert ad.qualification(s,p,sol)['objective_vector']==[1,7]
    sol['routes']=[];sol['unserved']=[0,1]
    assert ad.qualification(s,p,sol)['nonempty'] is False

def test_planar_graph_parity():
    s=sample();p=ad.adapt(s,'example');g=ad.planar_graph_input(p)
    # Synthetic coordinates only: same order, not a source coordinate conversion.
    q=copy.deepcopy(p);q['locations']=[{'lat':i,'lng':i} for i in range(3)]
    h=enc.graph_input(q)
    assert all(np.array_equal(g[k],h[k]) for k in g)
    ds,cs=ad.quantities(s,p);x=rev.sel.features(p,ds,cs)
    assert len(x)==len(rev.sel.FEATURES) and all(np.isfinite(list(x.values())))

def test_matrix_screens():
    a=sample()['matrix'];o=[0,2,1];b=a[np.ix_(o,o)]
    assert rev.screen_pair(rev.matrix_screen(a),rev.matrix_screen(a))=='ALIGNED_MATRIX_EXACT'
    assert rev.screen_pair(rev.matrix_screen(a),rev.matrix_screen(b))=='MATRIX_DISTRIBUTION_EXACT'
    a=np.array([[0,1000],[1200,0]])
    assert rev.screen_pair(rev.matrix_screen(a),rev.matrix_screen(a+[[0,1],[1,0]]))=='MATRIX_QUANTILE_NEAR'
    assert rev.screen_pair(rev.matrix_screen(a),rev.matrix_screen(a*2)) is None
    with pytest.raises(ValueError):rev.matrix_screen([[0.,1.],[1.,0.]])

def test_group_plan_and_quarantine():
    rows=[{'case_id':f'ortec:{i:02d}','path':str(i),'raw_sha256':str(i),'git_blob_sha1':str(i),
           'semantic_sha256':str(i),'customers':10,'vehicles_header':2,'capacity':10,
           'status':'PARSED_REVIEW_REQUIRED'} for i in range(24)]
    rows[1]['semantic_sha256']=rows[0]['semantic_sha256'];rows[2]['status']='RESERVED_LINK'
    rows[6]['customers']=11
    v3={'plan':{'rows':[{'case_id':'old','v3_group_id':'old'}],'counts':{'v2_train':1},
                'new_evaluation_ids':[],'folds':[{'fold':0,'nested_fit_ids':{'all_new_groups':['old']},
                'test_ids':[],'calibration_dependence_ids':[]}]}}
    links=[['ortec:00','ortec:01'],['ortec:02','ortec:03'],['ortec:04','ortec:05']]
    cross=[{'external_id':'ortec:04','old_id':'old','reason':'ALIGNED_MATRIX_EXACT'}]
    args=(links,cross,[{'case_id':'unknown','stops':11}],v3)
    r=rev.plan_external(rows,*args)
    assert r==rev.plan_external(list(reversed(rows)),*args)
    assert r['counts']['quarantined']==5 and r['counts']['semantic_alias']==1
    tr={x['external_group_id'] for x in r['external_rows'] if x['role']=='external_train'}
    ev={x['external_group_id'] for x in r['external_rows'] if x['role']=='external_evaluation'}
    assert not tr&ev
    sizes=r['folds'][0]['nested_fit_ids']
    assert sizes['v3_baseline']==['old']
    assert set(sizes['v3_baseline'])<=set(sizes['half_external_groups'])<=set(sizes['all_external_groups'])
    assert not set(r['external_evaluation_ids'])&set(sizes['all_external_groups'])

def test_review_hash_guard(tmp_path,monkeypatch):
    p=tmp_path/'review.json';eb.write_new(p,{'plan':{}})
    a=SimpleNamespace(review=p,expected_sha='bad')
    with pytest.raises(ValueError,match='review hash'):cli.load_review(a)
    a.expected_sha=de.sha(p)
    monkeypatch.setattr(cli,'inspect',lambda a:{'changed':True})
    with pytest.raises(ValueError,match='review/source drift'):cli.load_review(a)

@pytest.mark.parametrize('tamper',[False,True])
def test_freeze_replay(tmp_path,monkeypatch,tamper):
    s=sample();p=ad.adapt(s,'example');sol=solution();sc=ad.qualification(s,p,sol)
    d=tmp_path/'qual'/'cases'/'example';d.mkdir(parents=True)
    eb.write_new(d/'solution.json',sol);eb.write_new(d/'score.json',sc)
    rec={'case_id':'example','status':'VERIFIED','solution_sha256':de.sha(d/'solution.json'),
         'score_sha256':de.sha(d/'score.json'),**sc}
    eb.write_new(d/'result.json',rec)
    prop={'gate_pass':True,'review_sha256':'reviewed','task':ad.TASK,'status':'REVIEW_REQUIRED_NOT_FROZEN',
          'evidence':[rec],'counts':{'VERIFIED':1}}
    proposal=tmp_path/'qual'/'proposal.json';eb.write_new(proposal,prop)
    a=SimpleNamespace(reviewer='test',rationale='synthetic validation',v3=tmp_path/'v3.json',
                      evidence=proposal.parent,proposal_sha=de.sha(proposal),expected_sha='reviewed')
    review={'source':{},'plan':{'external_rows':[{'case_id':'example','role':'external_train'}],
                                'limitations':[]}}
    monkeypatch.setattr(cli,'load_review',lambda a:review)
    monkeypatch.setattr(rev,'source_entries',lambda:{})
    monkeypatch.setattr(cli,'case_input',lambda *args:(s,p))
    dest=tmp_path/'frozen_dataset_v4.json'
    if tamper:
        (d/'solution.json').write_text('{}')
        with pytest.raises(ValueError,match='route evidence drift'):cli.freeze(a)
        assert not dest.exists()
    else:
        cli.freeze(a);m=de.read(dest)
        assert m['dataset_version']==4
        assert m['manifest_sha256_self']==de.digest({k:v for k,v in m.items() if k!='manifest_sha256_self'})
        with pytest.raises(ValueError,match='already exists'):cli.freeze(a)
