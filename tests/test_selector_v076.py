import copy
import pytest
from app import selector_calibration as c, algorithm_selector as sel, portfolio as pf


def rows(n=20):
    out=[]
    for i in range(n):
        x=dict.fromkeys(sel.FEATURES,0.1); x['log_visits']=i/20; x['minimize_vehicles']=float(i%2)
        r={'case_id':f'p{i:02d}','split':'na_train','status':'VERIFIED','stops':100+i,'vehicles':8,'features':x,'measurements':{}}
        for u in sel.LEVELS:
            r['measurements'][str(u)]={}
            for j,a in enumerate(pf.ARMS):
                v=[(i*7+j*3+u)%40,5,1000+30*i+10*j-u]
                r['measurements'][str(u)][a]={'unserved_count':v[0],'used_vehicle_count':v[1],'total_travel_seconds':v[2],'objective_vector':v if i%2 else [v[0],v[2]],'algorithm_seconds':1.+j,'evaluations':25*u,'stop_reason':'evaluation_cap'}
        out.append(r)
    return out


def test_case_max_and_finite_rank():
    assert c.case_score([{'lo':0,'hi':10,'actual':20},{'lo':30,'hi':40,'actual':0}],100)==.3
    assert c.conformal_quantile(list(range(10)))==(9,10)
    with pytest.raises(ValueError):c.conformal_quantile([0]*8)


def test_nested_disjoint_and_widening():
    data=rows(); before=copy.deepcopy(data); report=c.calibrate(data,100)
    ids={r['case_id'] for r in data}; held=[]
    for f in report['folds']:
        a,b,t=(set(f[k]) for k in ('fit_ids','calibration_ids','test_ids'))
        assert not (a&b or a&t or b&t) and a|b|t==ids
        held+=f['test_ids']
    assert len(held)==len(set(held))==len(ids)
    m=report['metrics']; assert m['raw']['observations']==20*16
    assert m['calibrated']['covered']>=m['raw']['covered']
    assert m['calibrated']['covered_cases']>=m['raw']['covered_cases']
    assert m['calibrated']['mean_interval_width_fraction']>=m['raw']['mean_interval_width_fraction']
    final=report['final']; assert set(final['fit_ids']).isdisjoint(final['calibration_ids'])
    assert final['model']['train_ids']==final['fit_ids'] and data==before
    assert report==c.calibrate(list(reversed(data)),100)


def test_reject_leakage_and_duplicate():
    r=rows(); r[0]['split']='na_validation'
    with pytest.raises(ValueError,match='NA Train'):c.calibrate(r,100)
    r[0]['split']='na_train';r[0]['case_id']=r[1]['case_id']
    with pytest.raises(ValueError,match='unique'):c.calibrate(r,100)


def test_reject_incomplete_or_overbudget():
    r=rows(); del r[0]['measurements']['1'][pf.ARMS[0]]
    with pytest.raises(ValueError,match='incomplete sweep arms'):c.calibrate(r,100)
    r=rows();r[0]['measurements']['1'][pf.ARMS[0]]['evaluations']=26
    with pytest.raises(ValueError,match='invalid sweep budget'):c.calibrate(r,100)


def test_validation_run_refused(tmp_path):
    import json
    for name,obj in [('config.json',{'version':'0.7.4','scope':'selector_validation'}),('status.json',{}),('summary.json',{}),('selector_manifest.json',{})]:
        (tmp_path/name).write_text(json.dumps(obj))
    with pytest.raises(ValueError,match='Selector Train'):c.load_training(tmp_path)


def test_training_archive_integrity(tmp_path):
    import json
    from pathlib import Path
    def write(name,obj):
        p=tmp_path/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj))
    data=rows(); ids=[r['case_id'] for r in data]
    frozen={'rows':[]}
    for r in data:
        r['artifact_sha256']='synthetic-'+r['case_id']
        frozen['rows'].append({k:r[k] for k in ('case_id','split','stops','vehicles','artifact_sha256')}|{'disposition':'INCLUDED'})
        write('cases/'+r['case_id']+'/result.json',r)
    digest=c.canonical(frozen);write('frozen_dataset.json',frozen|{'manifest_sha256_self':digest})
    sources={}
    for mod in (sel,pf):
        p=Path(mod.__file__); (tmp_path/('frozen_'+p.name)).write_bytes(p.read_bytes()); sources[p.name]=c.sha(p)
    cfg={'version':'0.7.4','scope':'selector_train','protocol':sel.PROTOCOL,'budget_mode':'evaluations','holdout_accessed':False,'limit':100,'seed':42,'topk':4,'backend':'cpu','checkpoint_format':'test','source_hashes':sources,'manifest_sha256':digest,'model_run_id':'synthetic','planned_ids':ids}
    write('config.json',cfg);write('selector_model.json',{'protocol':sel.PROTOCOL,'cap':100,'train_ids':ids});write('selector_grouped_diagnostics.json',{})
    (tmp_path/'training_measurements.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
    write('selector_manifest.json',cfg|{'train_ids':ids,'hashes':{name:c.sha(tmp_path/name) for name in ('selector_model.json','training_measurements.jsonl','selector_grouped_diagnostics.json')}})
    summary={'gate_pass':True,'verified_cases':len(data)};write('summary.json',summary)
    write('status.json',{'run_id':'test','phase':'complete','done':True,'summary':summary,'config':cfg,'results':data,'processed':len(data),'total':len(data)})
    loaded,cap,source=c.load_training(tmp_path);assert loaded==data and cap==100 and source['run_id']=='test'
    with (tmp_path/'training_measurements.jsonl').open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='artifact hash mismatch'):c.load_training(tmp_path)
