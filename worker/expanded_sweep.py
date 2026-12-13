"""Native CLI: measure only new Dataset v2 training cases with frozen v0.7.4 rankers."""
import argparse
import json
import time
from pathlib import Path

from app import graph_feature_experiment as exp, algorithm_selector as sel, portfolio as pf, fleet_or
from app import expanded_benchmark as eb
from worker import neural_experiment as ne, selector_experiment as se, graph_backend as gb


def run(root, training_dir, profile, output, check_only=False):
    root=Path(root).resolve(); training_dir=Path(training_dir); profile=Path(profile);output=Path(output)
    old,cap,source,manifest,rows=exp.inputs(root,training_dir,profile)
    cfg=exp.de.read(training_dir/'config.json')
    v1=exp.de.read(root/'fleet_selections/frozen_dataset.json')
    exp.de.require(se.source_hashes()==cfg['source_hashes'],'original search source mismatch')
    backend=gb.info()
    for key in ('backend','checkpoint_format','mlx_version','jax_version','flax_version','optax_version'):
        if key in cfg:exp.de.require(backend.get(key)==cfg[key],'backend version mismatch: '+key)
    params,md=ne.model_load(root,cfg['model_run_id'],v1,rollout=True)
    pp,parent=ne.model_load(root,md['imitation_run_id'],v1)
    exp.de.require(md==exp.de.read(training_dir/'source_model_manifest.json') and parent==exp.de.read(training_dir/'source_imitation_manifest.json'),'ranker manifest mismatch')
    exp.de.require(parent==exp.de.read(ne.folder(root,cfg['model_run_id'])/'source_imitation_manifest.json'),'rollout parent changed')
    new=[r for r in rows if r['origin']=='region_extension']
    exp.de.require(len(new)==28,'unexpected new training cohort')
    exp.new_output(output,root,training_dir,profile)
    if check_only:
        for row in new:
            fleet_or.supported(eb.load_case(profile,row))
        print('Preflight PASS:',len(new),'new train cases;',backend,'cap',cap,'seed',cfg['seed'],'topk',cfg['topk'],flush=True)
        return True
    output.mkdir(parents=True,exist_ok=False)
    provenance=exp.measurement_source(training_dir,manifest,source)
    provenance['native_source_hashes']=se.source_hashes()
    provenance['backend']=backend
    eb.write_new(output/'config.json',provenance)
    nr=gb.ranker();predict=nr.Predictor(params);imitation=nr.Predictor(pp)
    t=time.perf_counter();predict.warm();imitation.warm();warm=time.perf_counter()-t
    results=[]
    for i,row in enumerate(new):
        case=output/'cases'/row['case_id'];case.mkdir(parents=True)
        r={'case_id':row['case_id'],'split':'na_train','stops':row['stops'],'vehicles':row['vehicles'],'artifact_sha256':row['artifact_sha256']}
        try:
            p=eb.load_case(profile,row);ds,cs=fleet_or.supported(p)
            t=time.perf_counter();r['features']=sel.features(p,ds,cs);r['feature_seconds']=time.perf_counter()-t
            r['measurements']={}
            for u in sel.LEVELS:
                met,rec=pf.allocated_search(p,case/f'budget_{u}',{a:cap*u//4 for a in pf.ARMS},cfg['seed'],cfg['topk'],predict,imitation,i+len(old)+u,ne.verify_trace,row['fleet_feasibility_status'])
                exp.de.require(rec['status']=='VERIFIED','nonverified portfolio')
                r['measurements'][str(u)]=met
            r['status']='VERIFIED'
        except Exception as e:
            r.update(status='BLOCKED',error=str(e))
        eb.write_new(case/'result.json',r);results.append(r)
        print(r['case_id'],r['status'],flush=True)
    exp.de.require(se.source_hashes()==cfg['source_hashes'],'search source changed during run')
    exp.de.require(exp.de.sha(root/'fleet_selections/frozen_dataset_v2.json')==provenance['v2_file_sha256'],'dataset changed')
    eb.write_new(output/'measurements.json',results)
    gate=len(results)==28 and all(r['status']=='VERIFIED' for r in results)
    eb.write_new(output/'summary.json',{'gate_pass':gate,'cases':len(results),'verified_cases':sum(r['status']=='VERIFIED' for r in results),'warmup_seconds':warm,'measurements_sha256':exp.de.sha(output/'measurements.json'),'config_sha256':exp.de.sha(output/'config.json')})
    print('Sweep gate:',gate,flush=True)
    return gate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts'))
    p.add_argument('--training-dir',type=Path,required=True);p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    if not run(a.root,a.training_dir,a.profile,a.output,a.check_only):raise SystemExit(2)


if __name__=='__main__':main()
