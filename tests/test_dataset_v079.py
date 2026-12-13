import copy
import csv
import gzip
import hashlib
import json
import pytest
from app import dataset_expansion as d, fleet_schema


def raw(cid):
    return {'name':cid,'type':'cvrp','locations':[{'lat':40.,'lng':-80.},{'lat':40.1,'lng':-80.1}],
            'visits':[{'id':'a','location':0,'duration':10,'demand':1},{'id':'b','location':1,'duration':10,'demand':1}],
            'vehicles':[{'id':i,'start_location':0,'end_location':0,'shift_start_time':0,'shift_end_time':1000,'capacity':2} for i in (0,1)],
            'distances':[[0,10],[20,0]],'minimize_vehicles':False}


def fixture(tmp_path):
    profile=tmp_path/'profile';profile.mkdir();(profile/'fleet_cases').mkdir()
    ids=['pb-8001','pb-8002','pb-8003']; rev='a'*40
    manifest='name,type,num_visits\n'+''.join(f'{cid},cvrp,2\n' for cid in ids)
    (profile/'source_manifest.csv').write_text(manifest);mh=d.sha(profile/'source_manifest.csv')
    base={'revision':rev,'manifest_sha256':mh,'rows':[]};fb=copy.deepcopy(base);records=[]
    for i,cid in enumerate(ids):
        source=raw(cid);source['distances'][0][1]+=i
        p,r=fleet_schema.analyze(source);h=hashlib.sha256(json.dumps(source).encode()).hexdigest()
        p['provenance']={'raw_sha256':h,'revision':rev}
        path=profile/'fleet_cases'/f'{cid}.json.gz'
        with gzip.open(path,'wt') as f:json.dump(p,f)
        r.update(case_id=cid,raw_status='READ',raw_type='cvrp',manifest_type='cvrp',manifest_stops=2,stops=2,vehicles=2,region='NA' if i<2 else 'OTHER_OR_MIXED',revision=rev,raw_sha256=h,fleet_artifact_sha256=d.sha(path))
        records.append(r);base['rows'].append({'case_id':cid,'raw_sha256':h})
        if i==0:fb['rows'].append({k:r[k] for k in ('case_id','raw_sha256','fleet_source_canonical_sha256')})
    (profile/'schema_audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    (profile/'status.json').write_text(json.dumps({'phase':'complete','done':True,'profile_id':'synthetic'}))
    (profile/'dataset_profile.json').write_text(json.dumps({'coverage_complete':True,'revision':rev,'manifest_sha256':mh,'manifest_rows':3,'raw_read_rows':3}))
    frozen={'revision':rev,'manifest_sha256':mh,'rows':[fb['rows'][0]|{'split':'na_train','disposition':'INCLUDED'}],'splits':{'na_train':[ids[0]]}}
    frozen['manifest_sha256_self']=d.digest(frozen);f=tmp_path/'frozen.json';f.write_text(json.dumps(frozen))
    return profile,f,base,fb


def test_complete_audit_preserves_old_split(tmp_path):
    p,f,b,fb=fixture(tmp_path);before=f.read_bytes();r=d.audit(p,f,b,fb)
    assert r['counts']=={'OLD_INCLUDED':1,'SAME_CONTRACT_CANDIDATE':1,'REGION_EXTENSION_REVIEW':1}
    assert r['strict_candidates']['NA']==['pb-8002'] and r['region_extension_candidates']==['pb-8003']
    assert r['expansion_scenarios']['keep_existing_splits']['max_train_before_new_validation_and_solver_audit']==2
    assert f.read_bytes()==before


def test_tampered_artifact_rejected(tmp_path):
    p,f,b,fb=fixture(tmp_path)
    with (p/'fleet_cases/pb-8002.json.gz').open('ab') as x:x.write(b'bad')
    with pytest.raises(ValueError,match='artifact hash mismatch'):d.audit(p,f,b,fb)


def test_partial_profile_rejected(tmp_path):
    p,f,b,fb=fixture(tmp_path);(p/'status.json').write_text('{"phase":"partial","done":true}')
    with pytest.raises(ValueError,match='complete source profile'):d.audit(p,f,b,fb)


def test_graph_directed_features():
    p=fleet_schema.normalize(raw('pb-8001'));g=d.summarize_graph(p)
    assert g['sampled_locations']==2 and g['mean_directed_travel_seconds']==15
    assert g['directed_asymmetry']==pytest.approx(1/3)
    assert g['median_nearest_out_seconds']==15 and g['window_fraction']==0


def test_capacity_and_unknown_not_relaxed():
    r={'fleet_schema_status':'PRESERVED','region':'NA','raw_type':'cvrp','vehicles':2,'positive_demand_preserved':1,'raw_capacity_utilization':None,'capacity_semantics':'PARTIALLY_DEFINED','fleet_features':{'multiple_windows':True},'unmodeled_fields':['source.x']}
    assert set(d.classify(r,False))=={'CAPACITY_PARTIALLY_DEFINED','MULTIPLE_WINDOWS','UNMODELED_FIELDS','OR_ADAPTER_REJECTED'}


def test_duplicate_candidates_blocked():
    rows=[{'case_id':a,'region':'NA','reasons':[],'name_free_sha256':'same'} for a in ('a','b')]
    f={'rows':[{'case_id':'a','split':'na_train','disposition':'INCLUDED'}]}
    r=d.build_report(rows,f)
    assert r['counts']=={'OLD_INCLUDED':1,'DUPLICATE_REVIEW':1} and r['strict_candidates']['NA']==[]


def test_frozen_digest_mismatch(tmp_path):
    p,f,b,fb=fixture(tmp_path);x=json.loads(f.read_text());x['rows'][0]['split']='na_validation';f.write_text(json.dumps(x))
    with pytest.raises(ValueError,match='frozen manifest digest mismatch'):d.audit(p,f,b,fb)
