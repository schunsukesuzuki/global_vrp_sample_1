"""Native Stage B CLI for all reviewed Dataset v3 additions."""
import argparse
import time
from pathlib import Path
from app import graph_feature_experiment as v80, dataset_v3_sweep as v3s, dataset_expansion as de
from app import algorithm_selector as sel, portfolio as pf, fleet_or, expanded_benchmark as eb
from worker import neural_experiment as ne, selector_experiment as se, graph_backend as gb

def run(root,training_dir,profile,output,check_only=False,resume=False):
    root=Path(root).resolve();training_dir=Path(training_dir);profile=Path(profile);output=Path(output)
    old,cap,source,v2,_=v80.inputs(root,training_dir,profile)
    v3,path,rows=v3s.frozen(root,profile,v2)
    cfg=de.read(training_dir/'config.json');v1=de.read(root/'fleet_selections/frozen_dataset.json')
    de.require(se.source_hashes()==cfg['source_hashes'],'original search source mismatch')
    backend=gb.info()
    for key in ('backend','checkpoint_format','mlx_version','jax_version','flax_version','optax_version'):
        if key in cfg:de.require(backend.get(key)==cfg[key],'backend version mismatch: '+key)
    params,md=ne.model_load(root,cfg['model_run_id'],v1,rollout=True)
    pp,parent=ne.model_load(root,md['imitation_run_id'],v1)
    de.require(md==de.read(training_dir/'source_model_manifest.json') and parent==de.read(training_dir/'source_imitation_manifest.json'),'ranker manifest mismatch')
    de.require(parent==de.read(ne.folder(root,cfg['model_run_id'])/'source_imitation_manifest.json'),'rollout parent changed')
    provenance=v3s.provenance(training_dir,v2,source,v3,path)|{'native_source_hashes':se.source_hashes(),'backend':backend,
                  'stage_implementation_sha256':{Path(__file__).name:de.sha(Path(__file__)),Path(v3s.__file__).name:de.sha(Path(v3s.__file__))}}
    forbidden=[training_dir.resolve(),profile.resolve(),(root/'fleet_selections').resolve(),(root/'neural_runs').resolve(),(root/'expanded_sweep_v080').resolve(),(root/'dataset_v3_v084').resolve()]
    de.require(not any(output.resolve().is_relative_to(f) for f in forbidden),'output overlaps existing evidence')
    if check_only:
        for row in rows:fleet_or.supported(eb.load_case(profile,row))
        print('Preflight PASS:',len(rows),'new cases (109 train, 27 evaluation);',backend,'cap',cap,'seed',cfg['seed'],'topk',cfg['topk'],'v3 self',v3['manifest_sha256_self'],flush=True)
        return True
    if resume:
        de.require(output.is_dir() and de.read(output/'config.json')==provenance,'resume provenance mismatch')
        de.require(not (output/'summary.json').exists() and not (output/'measurements.json').exists(),'run already finalized')
        # Fail closed on incomplete or blocked case directories, never overwrite evidence.
        for case in (output/'cases').glob('*'):
            de.require(case.is_dir() and case.name in {r['case_id'] for r in rows} and (case/'result.json').is_file(),'partial/unknown case directory; preserve it and use a new run')
            de.require(de.read(case/'result.json')['status']=='VERIFIED','blocked case; inspect evidence before fresh run')
    else:
        output.mkdir(parents=True,exist_ok=False);eb.write_new(output/'config.json',provenance)
    nr=gb.ranker();predict=nr.Predictor(params);imitation=nr.Predictor(pp)
    t=time.perf_counter();predict.warm();imitation.warm();warm=time.perf_counter()-t
    results=[]
    for i,row in enumerate(rows):
        cid=row['case_id'];case=output/'cases'/cid
        if resume and case.exists():
            r=v3s.validate_case(case,row,de.read(case/'result.json'),profile,cfg)
            results.append(r);print(i+1,'/',len(rows),cid,'REPLAYED',flush=True);continue
        case.mkdir(parents=True)
        r={'case_id':cid,'split':row['v3_role'],'v3_role':row['v3_role'],'group_id':row['v3_group_id'],
           'stops':row['stops'],'vehicles':row['vehicles'],'artifact_sha256':row['artifact_sha256']}
        try:
            p=eb.load_case(profile,row);ds,cs=fleet_or.supported(p)
            t=time.perf_counter();r['features']=sel.features(p,ds,cs);r['feature_seconds']=time.perf_counter()-t
            r['measurements']={}
            for u in sel.LEVELS:
                met,rec=pf.allocated_search(p,case/f'budget_{u}',{a:cap*u//4 for a in pf.ARMS},cfg['seed'],cfg['topk'],predict,imitation,i+74+u,ne.verify_trace,row['fleet_feasibility_status'])
                de.require(rec['status']=='VERIFIED','nonverified portfolio')
                r['measurements'][str(u)]=met
            r['status']='VERIFIED'
            v3s.validate_case(case,row,r,profile,cfg)
        except Exception as e:r.update(status='BLOCKED',error=str(e))
        eb.write_new(case/'result.json',r);results.append(r)
        print(i+1,'/',len(rows),cid,row['v3_role'],r['status'],flush=True)
        if r['status']!='VERIFIED':
            print('Blocked:',r['error'],'; evidence preserved; no successful summary written',flush=True)
            return False
    de.require(se.source_hashes()==cfg['source_hashes'] and de.sha(path)==provenance['v3_file_sha256'] and de.sha(root/'fleet_selections/frozen_dataset_v2.json')==provenance['v2_file_sha256'],'source changed during sweep')
    de.require(len(results)==136 and all(r['status']=='VERIFIED' for r in results),'incomplete sweep')
    eb.write_new(output/'measurements.json',results)
    eb.write_new(output/'summary.json',{'gate_pass':True,'cases':len(results),'verified_cases':len(results),'train_cases':109,'evaluation_cases':27,
                'observations':len(results)*16,'warmup_seconds_this_invocation':warm,
                'measurements_sha256':de.sha(output/'measurements.json'),'config_sha256':de.sha(output/'config.json')})
    print('Sweep gate: PASS; 136 cases, 2176 observations',flush=True)
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts'))
    for name in ('training-dir','profile','output'):p.add_argument('--'+name,type=Path,required=True)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--check-only',action='store_true');mode.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if not run(a.root,a.training_dir,a.profile,a.output,a.check_only,a.resume):raise SystemExit(2)

if __name__=='__main__':main()
