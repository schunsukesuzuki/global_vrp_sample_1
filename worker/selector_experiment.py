"""Native v0.7.4 selector lifecycle. Fit exclusively on NA Train measurements."""
import hashlib,time,traceback
from pathlib import Path
from collections import Counter
from app import algorithm_selector as sel, portfolio as pf, dataset_profile as dp, fleet_selection as fs, fleet_or, objective_experiment as oe, journal
from worker import neural_experiment as ne

SCOPES=('selector_train','selector_smoke','selector_validation')
VERSION='0.7.4'

def source_hashes():
    from app import neural_search, neural_features, objective_eval, fleet_verify, local_search
    return {Path(m.__file__).name:fs.file_hash(Path(m.__file__)) for m in (sel,pf,ne,neural_search,neural_features,objective_eval,fleet_verify,local_search,fleet_or)}|{Path(__file__).name:fs.file_hash(Path(__file__))}|{name:fs.file_hash(Path(__file__).with_name(name)) for name in ('graph_backend.py','graph_weights.py','mlx_ranker.py','neural_ranker.py')}

def case_seed(seed,cid):return int.from_bytes(hashlib.sha256(f'{seed}:{cid}'.encode()).digest()[:4],'little')

def load_selector(root,sid,m,cfg,md,parent):
    d=ne.folder(root,sid);status=dp.read(d/'status.json');manifest=dp.read(d/'selector_manifest.json')
    if status['phase']!='complete' or status['config']['scope']!='selector_train' or status['config']['version']!=VERSION or not dp.read(d/'summary.json')['gate_pass']:raise ValueError('completed v0.7.4 Selector Train required')
    expected={k:cfg[k] for k in ('manifest_sha256','model_run_id','limit','seed','topk','backend','checkpoint_format','source_hashes')}
    if any(manifest.get(k)!=v for k,v in expected.items()):raise ValueError('selector provenance/config mismatch; match trained cap, seed, top-k, model and backend')
    if manifest['train_ids']!=[r['case_id'] for r in ne.rows_for(m,'train')]:raise ValueError('selector train cohort mismatch')
    if dp.read(d/'source_model_manifest.json')!=md or dp.read(d/'source_imitation_manifest.json')!=parent:raise ValueError('selector NN manifests changed')
    for f,h in manifest['hashes'].items():
        if f not in ('selector_model.json','training_measurements.jsonl','selector_grouped_diagnostics.json') or fs.file_hash(d/f)!=h:raise ValueError('selector artifact hash mismatch')
    if set(manifest['hashes'])!={'selector_model.json','training_measurements.jsonl','selector_grouped_diagnostics.json'}:raise ValueError('selector incomplete hashes')
    model=dp.read(d/'selector_model.json')
    if model['train_ids']!=manifest['train_ids'] or model['protocol']!=sel.PROTOCOL or model['cap']!=cfg['limit']:raise ValueError('selector model mismatch')
    return model,manifest

def evaluation_summary(results):
    valid=[r for r in results if r['status']=='VERIFIED'];keys=('uniform','adaptive','nn_only')+pf.ARMS
    out={'gate_pass':bool(results) and len(valid)==len(results),'status_counts':dict(Counter(r['status'] for r in results)), 'verified_cases':len(valid),'policies':{},'allocation_reasons':dict(Counter(r['decision']['reason'] for r in valid)), 'note':'Same total replay CAP B per policy, not equal actual evaluations or time. NA Validation previously explored; training performance measurements use in-sample frozen NNs. No EU reads.'}
    for key in keys:
        ps=[r['policies'][key] for r in valid];out['policies'][key]={'cases':len(ps),'served':sum(x['served_count'] for x in ps),'unserved':sum(x['unserved_count'] for x in ps),'all_served_cases':sum(x['all_served'] for x in ps),'travel_seconds':sum(x['total_travel_seconds'] for x in ps),'evaluations':sum(x['evaluations'] for x in ps),'total_cap':sum(x['total_cap'] for x in ps),'algorithm_seconds':sum(x['algorithm_seconds'] for x in ps),'selection_seconds':sum(x['selection_seconds'] for x in ps),'policy_wall_seconds':sum(x['policy_wall_seconds'] for x in ps),'selected_arms':dict(Counter(x['selected_arm'] for x in ps)),'allocated_evaluations':{a:sum(x['allocated_evaluations'][a] for x in ps) for a in pf.ARMS}}
    out['adaptive_vs']={key:dict(Counter(pf.outcome(r['policies'][key]['objective_vector'],r['policies']['adaptive']['objective_vector']) for r in valid)) for key in keys if key!='adaptive'}
    out['prediction_seconds']=sum(r['prediction_seconds'] for r in valid);out['feature_seconds']=sum(r['feature_seconds'] for r in valid)
    same=[r for r in valid if r['policies']['adaptive']['objective_vector'][:-1]==r['policies']['uniform']['objective_vector'][:-1]];out['same_higher_priority_travel']={'cases':len(same),'uniform_seconds':sum(r['policies']['uniform']['total_travel_seconds'] for r in same),'adaptive_seconds':sum(r['policies']['adaptive']['total_travel_seconds'] for r in same),'note':'Same higher-priority metrics; visit sets need not be identical.'}
    return out

def run(root,rid,scope,mode,limit,seed,topk,steps,model_run_id,selector_run_id):
    root=Path(root).resolve();d=ne.folder(root,rid);d.mkdir(parents=True,exist_ok=True);results=[];total=0
    cfg={'version':VERSION,'protocol':sel.PROTOCOL,'scope':scope,'budget_mode':mode,'limit':int(limit),'seed':seed,'topk':topk,'steps':steps,'model_run_id':model_run_id,'selector_run_id':selector_run_id,'holdout_accessed':False,'source_hashes':source_hashes(),'design':'frozen existing NNs; NA Train only budget sweep; independent NA Validation evaluation; no cross-fit neural retraining'}
    def status(phase,done=False,**kw):dp.atomic(d/'status.json',{'run_id':rid,'config':cfg,'phase':phase,'done':done,'processed':len(results),'total':total,'results':results,**kw})
    def log(kind,x):journal.append(root,kind,x,run_id=rid,version=VERSION)
    try:
        if scope not in SCOPES or mode!='evaluations' or limit!=int(limit):raise ValueError('invalid selector scope or budget mode')
        cap=int(limit);sel.allocations(cap)
        from worker import graph_backend as gb
        cfg.update(gb.info());nr=gb.ranker();m=oe.frozen_checked(root);cfg['manifest_sha256']=m['manifest_sha256_self'];dp.atomic(d/'frozen_dataset.json',m)
        training=scope=='selector_train';rows=ne.rows_for(m,'train' if training else 'smoke' if scope=='selector_smoke' else 'na_validation');total=len(rows);cfg['planned_ids']=[r['case_id'] for r in rows]
        if not rows:raise ValueError('empty cohort')
        params,md=ne.model_load(root,model_run_id,m,rollout=True);pp,parent=ne.model_load(root,md['imitation_run_id'],m)
        if parent!=dp.read(ne.folder(root,model_run_id)/'source_imitation_manifest.json'):raise ValueError('imitation comparator manifest changed')
        dp.atomic(d/'source_model_manifest.json',md);dp.atomic(d/'source_imitation_manifest.json',parent)
        if not training:
            model,manifest=load_selector(root,selector_run_id,m,cfg,md,parent);dp.atomic(d/'source_selector_manifest.json',manifest);dp.atomic(d/'source_selector_model.json',model)
            if set(model['train_ids'])&set(cfg['planned_ids']):raise ValueError('train/eval overlap')
        dp.atomic(d/'config.json',cfg)
        from app import neural_search, neural_features, objective_eval, fleet_verify, local_search
        for module in (sel,pf,ne,neural_search,neural_features,objective_eval,fleet_verify,local_search,fleet_or): (d/('frozen_'+Path(module.__file__).name)).write_bytes(Path(module.__file__).read_bytes())
        (d/'frozen_selector_experiment.py').write_bytes(Path(__file__).read_bytes())
        for name in ('graph_backend.py','graph_weights.py','mlx_ranker.py','neural_ranker.py'):(d/('frozen_'+name)).write_bytes(Path(__file__).with_name(name).read_bytes())
        log('neural_started',cfg);status('running')
        predict=nr.Predictor(params);imitation=nr.Predictor(pp);t=time.perf_counter();predict.warm();imitation.warm();warm=time.perf_counter()-t;dp.atomic(d/'inference_setup.json',{'warmup_seconds':warm})
        for i,row in enumerate(rows):
            case=d/'cases'/row['case_id'];case.mkdir(parents=True);r={'case_id':row['case_id'],'split':row['split'],'stops':row['stops']}
            try:
                p,h=ne.load(root,m,row);r['artifact_sha256']=h;t=time.perf_counter();ds,cs=fleet_or.supported(p);r['features']=sel.features(p,ds,cs);r['feature_seconds']=time.perf_counter()-t;r['vehicles']=len(cs)
                if training:
                    if row['split']!='na_train':raise ValueError('selector training must be NA Train')
                    r['measurements']={};all_ok=True
                    for u in sel.LEVELS:
                        met,rec=pf.allocated_search(p,case/f'budget_{u}',{a:cap*u//4 for a in pf.ARMS},seed,topk,predict,imitation,i+u,ne.verify_trace,row.get('fleet_feasibility_status'))
                        r['measurements'][str(u)]=met;all_ok &= rec['status']=='VERIFIED'
                    r['status']='VERIFIED' if all_ok else 'SAFETY_TIMEOUT';dp.append(d/'training_measurements.jsonl',r)
                else:
                    # Decision persisted before any search on this validation case.
                    t=time.perf_counter();r['decision']=sel.choose(model,r['features'],r['stops'],r['vehicles'],case_seed(seed,row['case_id']));r['prediction_seconds']=time.perf_counter()-t;dp.atomic(case/'decision_before_search.json',r['decision'])
                    allocations={'uniform':pf.allocation(cap),'adaptive':r['decision']['selected_caps'],'nn_only':{a:cap//2 if a in ('imitation_topk','neural_topk') else 0 for a in pf.ARMS}}|{a:{b:cap if a==b else 0 for b in pf.ARMS} for a in pf.ARMS}
                    if any(sum(v.values())!=cap for v in allocations.values()):raise ValueError('policy cap mismatch')
                    r['policies']={};order=list(allocations);order=order[i%len(order):]+order[:i%len(order)];r['policy_order']=order
                    for j,key in enumerate(order):
                        t=time.perf_counter();_,rec=pf.allocated_search(p,case/key,allocations[key],seed,topk,predict,imitation,i+j,ne.verify_trace,row.get('fleet_feasibility_status'));rec['policy_wall_seconds']=time.perf_counter()-t;dp.atomic(case/key/'recommendation.json',rec);r['policies'][key]=rec
                    r['status']='VERIFIED' if all(x['status']=='VERIFIED' for x in r['policies'].values()) else 'SAFETY_TIMEOUT'
                    if allocations['adaptive']==allocations['uniform'] and r['status']=='VERIFIED' and r['policies']['adaptive']['objective_vector']!=r['policies']['uniform']['objective_vector']:raise ValueError('same allocation objective mismatch')
            except Exception as e:r.update(status='CASE_ERROR',error=str(e));(case/'traceback.txt').write_text(traceback.format_exc())
            results.append(r);dp.atomic(case/'result.json',r);dp.append(d/'case_results.jsonl',r);log('neural_case',{'case_id':r['case_id'],'status':r['status']});status('measuring' if training else 'evaluating')
        if oe.frozen_checked(root)['manifest_sha256_self']!=m['manifest_sha256_self'] or source_hashes()!=cfg['source_hashes']:raise ValueError('manifest or source changed')
        if training:
            gate=all(r['status']=='VERIFIED' for r in results) and len(results)==len(rows)
            summary={'gate_pass':gate,'training_cases':len(results),'verified_cases':sum(r['status']=='VERIFIED' for r in results),'sweep_cap_per_case':10*cap,'actual_evaluations':sum(v['evaluations'] for r in results for level in r.get('measurements',{}).values() for v in level.values()),'algorithm_seconds':sum(v['algorithm_seconds'] for r in results for level in r.get('measurements',{}).values() for v in level.values()),'note':'Selector fit only; frozen NN training cases are in-sample for the NNs. No validation performance claim.'}
            if gate:
                t=time.perf_counter();model=sel.fit(results,cap);dp.atomic(d/'selector_model.json',model);summary['fit_seconds']=time.perf_counter()-t;summary['observations_per_arm']=4*len(results);summary['independent_case_blocks']=len(results)
                status('fitting_diagnostics');diag=sel.grouped_diagnostics(results,cap,seed);dp.atomic(d/'selector_grouped_diagnostics.json',diag);summary['grouped_diagnostics']={k:v for k,v in diag.items() if k!='rows'}
                manifest={k:cfg[k] for k in ('manifest_sha256','model_run_id','limit','seed','topk','backend','checkpoint_format','source_hashes')}|{'protocol':sel.PROTOCOL,'train_ids':cfg['planned_ids'],'hashes':{f:fs.file_hash(d/f) for f in ('selector_model.json','training_measurements.jsonl','selector_grouped_diagnostics.json')}};dp.atomic(d/'selector_manifest.json',manifest)
        else:summary=evaluation_summary(results)
        summary['compile_warmup_seconds']=warm;dp.atomic(d/'summary.json',summary);log('neural_finished',summary);status('complete' if summary['gate_pass'] else 'blocked',True,summary=summary)
    except Exception as e:
        (d/'traceback.txt').write_text(traceback.format_exc());log('neural_failed',{'error':str(e)});status('failed',True,error=str(e))
