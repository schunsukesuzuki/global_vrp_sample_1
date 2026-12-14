"""A.2c native MLX qualification and matched four-arm/four-budget sweep."""
import argparse
import time
from pathlib import Path
from collections import Counter
import numpy as np
from app import ortec_sweep_v085 as sw, dataset_expansion as de, expanded_benchmark as eb
from app import graph_feature_experiment as v80, portfolio as pf
from worker import neural_experiment as ne, selector_experiment as se, graph_backend as gb

PIN_V3_CONFIG='7766cb7c19a9032ffaca76d0b167c60635f26147270a4e445449898232f8ffaf'
require=de.require

def inputs(a):
    root=a.root.resolve();training=a.training_dir.resolve()
    m,rows=sw.frozen(root/'fleet_selections/frozen_dataset_v4.json')
    require(de.sha(root/'fleet_selections/frozen_dataset_v3.json')==sw.rev.PIN_V3 and
            de.sha(root/'fleet_selections/frozen_dataset.json')==sw.rev.PIN_V1,'historical dataset drift')
    require(a.profile.name==m['source']['profile_id'],'profile identity')
    old,cap,source,v2,_=v80.inputs(root,training,a.profile)
    require(de.sha(a.v3_config)==PIN_V3_CONFIG,'reviewed v3 sweep config mismatch')
    prev=de.read(a.v3_config);cfg=de.read(training/'config.json')
    require(source==prev['historical_source'] and de.sha(training/'config.json')==prev['historical_config_sha256'],
            'historical training evidence mismatch')
    require(cap==sw.CAP and cfg['seed']==sw.SEED and cfg['topk']==sw.TOPK,'historical search protocol mismatch')
    native=se.source_hashes()
    require(native==cfg['source_hashes']==prev['native_source_hashes'],'historical native source mismatch')
    backend=gb.info()
    require(backend==prev['backend'] and backend['backend']=='mlx-gpu','native MLX backend/version drift')
    v1=de.read(root/'fleet_selections/frozen_dataset.json')
    params,md=ne.model_load(root,cfg['model_run_id'],v1,rollout=True)
    pp,parent=ne.model_load(root,md['imitation_run_id'],v1)
    require(md==de.read(training/'source_model_manifest.json') and
            parent==de.read(training/'source_imitation_manifest.json') and
            parent==de.read(ne.folder(root,cfg['model_run_id'])/'source_imitation_manifest.json'),'ranker manifests mismatch')
    require(sw.de.sha(sw.ns.__file__)==sw.PIN_NS and sw.de.sha(sw.nf.__file__)==sw.PIN_NF,'search kernel mismatch')
    # Check the pinned license; case loader checks each selected public blob and raw/semantic digest.
    source_manifest=de.read(sw.inv.MANIFEST)
    license_entry=[e for e in source_manifest['entries'] if e['role']=='license']
    require(len(license_entry)==1 and b'Attribution-NonCommercial 4.0' in sw.inv.checked_bytes(a.source,license_entry[0]),'license mismatch')
    config={'version':'0.8.5','protocol':sw.PROTOCOL,'task':sw.ad.TASK,
            'v4_file_sha256':sw.PIN_V4,'v4_self_sha256':sw.PIN_SELF,'v3_file_sha256':sw.rev.PIN_V3,
            'v3_config_sha256':PIN_V3_CONFIG,'historical_source':source,'native_source_hashes':native,
            'backend':backend,'ranker_manifest_digest':de.digest(md),'imitation_manifest_digest':de.digest(parent),
            'model_run_id':cfg['model_run_id'],'imitation_run_id':md['imitation_run_id'],
            'source_manifest_sha256':m['source']['source_manifest_sha256'],
            'cap':sw.CAP,'seed':sw.SEED,'topk':sw.TOPK,'arms':list(pf.ARMS),
            'levels':{str(u):sw.CAP*u//4 for u in sw.sel.LEVELS},
            'stage_implementation_sha256':{'app/ortec_sweep_v085.py':de.sha(sw.__file__),
                                           'worker/ortec_sweep_v085.py':de.sha(__file__)},
            'numpy_version':np.__version__,'case_ids':[r['case_id'] for r in rows],
            'smoke_case_ids':[r['case_id'] for r in sw.smoke_rows(rows)],'smoke_cap':sw.SMOKE_CAP}
    nr=gb.ranker();predict=nr.Predictor(params);imitation=nr.Predictor(pp)
    return m,rows,config,predict,imitation

def input_check(p,ds,cs):
    f=sw.PlanarFeatures(p,ds,cs);n=len(ds);k=len(cs)
    for i in sorted({0,n//2,n-1}):
        v,z,e=f.pairs(i,list(range(k)))
        require((v.shape,z.shape,e.shape)==((k,sw.nf.VDIM),(k,sw.nf.KDIM),(k,sw.nf.EDIM)) and
                all(np.isfinite(x).all() for x in (v,z,e)),'native input shape/domain mismatch')
    return {'visits':n,'vehicles':k,'sampled_visits':len({0,n//2,n-1})}

class CountedPredictor:
    def __init__(self,predict):self.predict=predict;self.calls=0;self.pairs=0
    def __call__(self,v,k,e):
        r=self.predict(v,k,e)
        require(np.asarray(r).shape==(len(v),) and np.isfinite(r).all(),'native ranker output mismatch')
        self.calls+=1;self.pairs+=len(v)
        return r

def record_case(a,row,m,entries,directory,levels,index,predict,imitation):
    src,p,ds,cs,x=sw.load_case(a.source,row,m,entries)
    r={'case_id':row['case_id'],'split':row['role'],'v4_role':row['role'],'group_id':row['external_group_id'],
       'task':sw.ad.TASK,'raw_type':'cvrptw','stops':row['customers'],'vehicles':row['vehicles_header'],
       'raw_sha256':row['raw_sha256'],'artifact_sha256':de.digest(p),'features':x,'measurements':{},'evidence_sha256':{}}
    for u,limit in levels.items():
        offset=index+210+(int(u) if u.isdigit() else 1)
        met,hs=sw.search_level(src,p,ds,cs,directory/('budget_'+u),limit,offset,predict,imitation,ne.verify_trace)
        r['measurements'][u]=met;r['evidence_sha256'][u]=hs
    r['status']='VERIFIED'
    sw.validate_case(directory,row,r,src,p,x,ne.verify_trace,levels)
    return r

def replay_case(a,row,m,entries,directory,levels):
    src,p,_,_,x=sw.load_case(a.source,row,m,entries)
    return sw.validate_case(directory,row,de.read(directory/'result.json'),src,p,x,ne.verify_trace,levels)

def qualify(a,m,rows,config,predict,imitation):
    entries=sw.rev.source_entries();out=a.output
    out.mkdir(parents=True,exist_ok=False);eb.write_new(out/'config.json',config)
    checks={}
    for row in rows:
        _,p,ds,cs,_=sw.load_case(a.source,row,m,entries)
        checks[row['case_id']]=input_check(p,ds,cs)
    predict.warm();imitation.warm()
    results=[];pc=CountedPredictor(predict);ic=CountedPredictor(imitation)
    for i,row in enumerate(sw.smoke_rows(rows)):
        cid=row['case_id'];d=out/'cases'/cid;d.mkdir(parents=True)
        before=(pc.calls,ic.calls)
        try:
            r=record_case(a,row,m,entries,d,{'smoke':sw.SMOKE_CAP},i,pc,ic)
            require(pc.calls>before[0] and ic.calls>before[1],'both rankers must execute on each smoke case')
        except Exception as e:
            eb.write_new(d/'result.json',{'case_id':cid,'status':'BLOCKED','error':str(e)})
            raise
        eb.write_new(d/'result.json',r);results.append(r)
        print('Smoke',cid,'VERIFIED',flush=True)
    report={'status':'QUALIFIED_NOT_MEASURED','gate_pass':True,'config_sha256':de.sha(out/'config.json'),
            'input_checks':checks,'smoke_results':results,'smoke_result_sha256':{
                r['case_id']:de.sha(out/'cases'/r['case_id']/'result.json') for r in results},
            'ranker_calls':{'rollout':pc.calls,'imitation':ic.calls},'ranker_pairs':{'rollout':pc.pairs,'imitation':ic.pairs}}
    eb.write_new(out/'qualification.json',report)
    print('Native qualification PASS:',len(checks),'inputs,',len(results)*4,'smoke observations (not teacher labels); SHA256:',
          de.sha(out/'qualification.json'),flush=True)

def qualification_gate(a,m,rows,config,entries):
    d=a.qualification;path=d/'qualification.json'
    require(de.sha(path)==a.qualification_sha,'qualification report hash mismatch')
    r=de.read(path)
    require(r['gate_pass'] is True and r['status']=='QUALIFIED_NOT_MEASURED' and
            de.read(d/'config.json')==config and de.sha(d/'config.json')==r['config_sha256'],'qualification provenance drift')
    require(set(r['input_checks'])=={x['case_id'] for x in rows},'qualification input inventory')
    smoke=sw.smoke_rows(rows);require([x['case_id'] for x in r['smoke_results']]==[x['case_id'] for x in smoke],'smoke inventory')
    require(all(r['ranker_calls'][k]>=3 and r['ranker_pairs'][k]>=r['ranker_calls'][k] for k in ('rollout','imitation')),'ranker call evidence')
    for row,saved in zip(smoke,r['smoke_results']):
        case=d/'cases'/row['case_id']
        require(de.sha(case/'result.json')==r['smoke_result_sha256'][row['case_id']] and
                replay_case(a,row,m,entries,case,{'smoke':sw.SMOKE_CAP})==saved,'smoke evidence drift')

def sweep(a,m,rows,config,predict,imitation):
    entries=sw.rev.source_entries();qualification_gate(a,m,rows,config,entries)
    out=a.output;config=config|{'qualification_sha256':a.qualification_sha}
    if a.resume:
        require(out.is_dir() and de.read(out/'config.json')==config,'resume config drift')
        require(not (out/'summary.json').exists() and not (out/'measurements.json').exists(),'already finalized')
        by={r['case_id'] for r in rows}
        for d in (out/'cases').glob('*'):
            require(d.is_dir() and d.name in by and (d/'result.json').is_file() and
                    de.read(d/'result.json')['status']=='VERIFIED','partial/blocked case; preserve and start new run')
    else:
        out.mkdir(parents=True,exist_ok=False);eb.write_new(out/'config.json',config)
    t=time.perf_counter();predict.warm();imitation.warm();warm=time.perf_counter()-t
    results=[]
    for i,row in enumerate(rows):
        cid=row['case_id'];d=out/'cases'/cid
        if a.resume and d.exists():
            r=replay_case(a,row,m,entries,d,config['levels'])
        else:
            d.mkdir(parents=True)
            try:r=record_case(a,row,m,entries,d,config['levels'],i,predict,imitation)
            except Exception as e:
                eb.write_new(d/'result.json',{'case_id':cid,'status':'BLOCKED','error':str(e)})
                raise
            eb.write_new(d/'result.json',r)
        results.append(r);print(i+1,'/',len(rows),cid,row['role'],r['status'],flush=True)
    require(len(results)==248 and all(r['status']=='VERIFIED' for r in results),'incomplete sweep')
    require(se.source_hashes()==config['native_source_hashes'] and
            de.sha(a.root/'fleet_selections/frozen_dataset_v4.json')==sw.PIN_V4 and
            de.sha(sw.__file__)==config['stage_implementation_sha256']['app/ortec_sweep_v085.py'] and
            de.sha(__file__)==config['stage_implementation_sha256']['worker/ortec_sweep_v085.py'],'source drift during run')
    eb.write_new(out/'measurements.json',results)
    eb.write_new(out/'summary.json',{'gate_pass':True,'cases':len(results),'verified_cases':len(results),
        'train_cases':199,'evaluation_cases':49,'observations':len(results)*16,
        'warmup_seconds_this_invocation':warm,'measurements_sha256':de.sha(out/'measurements.json'),
        'config_sha256':de.sha(out/'config.json'),
        'result_sha256':{r['case_id']:de.sha(out/'cases'/r['case_id']/'result.json') for r in results}})
    print('Sweep gate: PASS; 248 cases, 3968 observations; SHA256:',de.sha(out/'measurements.json'),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('qualify','sweep'):
        q=sub.add_parser(command)
        q.add_argument('--root',type=Path,default=Path('artifacts'))
        for name in ('source','training-dir','profile','v3-config','output'):
            q.add_argument('--'+name,type=Path,required=True)
        if command=='sweep':
            q.add_argument('--qualification',type=Path,required=True)
            q.add_argument('--qualification-sha',required=True)
            q.add_argument('--resume',action='store_true')
    a=p.parse_args()
    forbidden=[a.source,a.training_dir,a.profile,a.root/'fleet_selections',a.root/'neural_runs',
               a.root/'expanded_sweep_v080',a.root/'expanded_sweep_v084',a.root/'dataset_v4_v085']
    if a.command=='sweep':forbidden.append(a.qualification)
    require(not any(a.output.resolve().is_relative_to(x.resolve()) for x in forbidden),'output overlaps input evidence')
    m,rows,cfg,predict,imitation=inputs(a)
    if a.command=='qualify':qualify(a,m,rows,cfg,predict,imitation)
    else:sweep(a,m,rows,cfg,predict,imitation)

if __name__=='__main__':main()
