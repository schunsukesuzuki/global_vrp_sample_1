"""Native Metal/CPU worker owns model fit and matched OR comparison; no EU case reads."""
import time,random,traceback,hashlib,re,platform
from pathlib import Path
from collections import Counter
import numpy as np
from app import dataset_profile as dp, fleet_selection as fs, fleet_experiment as fe, fleet_or, objective_solver, objective_eval as ev, objective_controls as controls, objective_experiment as oe, journal, neural_search as ns, neural_features as nf

PROTOCOL='fleet-neural-graph-dynamic-v2'
SCOPES=('controlled','train','smoke','na_validation','rollout_controlled','rollout_train','rollout_smoke','rollout_validation','portfolio_smoke','portfolio_validation')
VERSION='0.7.4'
def folder(root,rid):
    if not re.fullmatch('[a-f0-9]{12}',rid):raise ValueError('invalid neural run id')
    return Path(root)/'neural_runs'/rid

def load(root,m,row):
    if row['split'] not in ('na_train','na_validation'):raise ValueError('EU not allowed')
    p,h=fe.load_case(root,m['source_profile_id'],row)
    if h!=row['artifact_sha256']:raise ValueError('frozen artifact hash mismatch')
    return p,h

def teacher(root,m,row,p):
    if row['split']!='na_train':raise ValueError('teacher must be NA Train')
    d=fe.folder(root,m['source_run_id'])/'cases'/row['case_id']
    for name in ('result','solution','verification'):
        if fs.file_hash(d/(name+'.json'))!=row[name+'_sha256']:raise ValueError('teacher evidence mismatch: '+name)
    s=dp.read(d/'solution.json');sc=ev.score(p,s)
    if sc['verification']!=dp.read(d/'verification.json'):raise ValueError('teacher replay mismatch')
    return s

def rows_for(m,scope):
    if scope in ('train','rollout_train'):return [r for r in m['rows'] if r['split']=='na_train' and r['disposition']=='INCLUDED']
    if scope not in ('smoke','na_validation','rollout_smoke','rollout_validation','portfolio_smoke','portfolio_validation'):raise ValueError('invalid scope')
    rows=oe.rows_for(m,'na_validation')
    if scope in ('smoke','rollout_smoke','portfolio_smoke'):return sorted(rows,key=lambda r:(r['stops'],r['case_id']))[:2]
    return rows

def hash_tree(path):
    return {str(f.relative_to(path)):fs.file_hash(f) for f in sorted(path.rglob('*')) if f.is_file()}

def model_load(root,rid,m,rollout=False):
    from worker import graph_backend as gb
    from app import rollout_teacher as rt
    d=folder(root,rid);s=dp.read(d/'status.json');md=dp.read(d/'model_manifest.json')
    if s.get('phase')!='complete' or s['config']['scope']!=('rollout_train' if rollout else 'train') or md['manifest_sha256']!=m['manifest_sha256_self'] or md['feature_version']!=nf.FEATURE_VERSION or md['protocol']!=(rt.PROTOCOL if rollout else PROTOCOL):raise ValueError('incompatible trained model')
    if gb.selected()=='mlx' and (s['config'].get('version') not in ('0.7.1.2','0.7.2','0.7.3',VERSION) or md.get('activation')!='mlx.nn.gelu_approx'):raise ValueError('MLX checkpoint predates verified GELU gradient; retrain in v0.7.1.2')
    if md['train_ids']!=[r['case_id'] for r in rows_for(m,'train')]:raise ValueError('training cohort mismatch')
    if hash_tree(d/'checkpoint')!=md['checkpoint_hashes']:raise ValueError('checkpoint hash mismatch')
    if rollout:
        if hash_tree(d/'rollout_labels')!=md['rollout_audit_hashes'] or fs.file_hash(d/'teacher_pairs.npz')!=md['teacher_sha256']:raise ValueError('rollout evidence hash mismatch')
        if not md.get('imitation_run_id'):raise ValueError('missing imitation comparator')
    return gb.load(d/'checkpoint',md.get('checkpoint_format','orbax-v1')),md

def verify_trace(sol,sc):
    tr=sol['meta']['incumbent_trace'];vec=[tuple(x['objective_vector']) for x in tr]
    if not vec or vec[-1]!=tuple(sc['vector']) or any(b>a for a,b in zip(vec,vec[1:])):raise ValueError('invalid incumbent trace')
    if any(y['evaluations']<x['evaluations'] or y['elapsed_seconds']<x['elapsed_seconds'] for x,y in zip(tr,tr[1:])):raise ValueError('invalid trace counters')
    if sol['meta']['budget_mode']=='evaluations' and sol['meta']['evaluations']>sol['meta']['budget_limit']:raise ValueError('count exceeded')

def compare_case(p,case,mode,limit,seed,topk,predict,offset,proof=None,imitation=None):
    ds,cs=fleet_or.supported(p);arms=list(ns.ARMS);arms=arms[offset%3:]+arms[:offset%3];out={}
    if imitation is not None:arms.insert(offset%4,'imitation_topk')
    if mode=='wall':arms.insert(offset%len(arms),'classical_v06')
    for name in arms:
        if name=='classical_v06':sol=objective_solver.construct(p,limit,seed,ds,cs)
        else:
            sol=ns.solve(p,ds,cs,'neural_topk' if name=='imitation_topk' else name,mode,limit,seed,topk,imitation if name=='imitation_topk' else predict if name=='neural_topk' else None)
            if name=='imitation_topk':sol['meta']['arm']=name;sol['solver']+='-imitation'
        sc=ev.score(p,sol)
        if proof=='PROVEN_INFEASIBLE' and sc['verification']['all_served']:raise ValueError('proof contradiction')
        if name!='classical_v06':verify_trace(sol,sc)
        dp.atomic(case/(name+'_solution.json'),sol);dp.atomic(case/(name+'_verification.json'),sc)
        v=sc['verification'];meta=sol['meta'];out[name]={k:v[k] for k in ('served_count','unserved_count','used_vehicle_count','total_travel_seconds','all_served')}|{'objective_vector':sc['vector'],'algorithm_seconds':meta['algorithm_seconds'],'evaluations':meta.get('evaluations'),'insertion_trials_legacy':meta.get('insertion_trials'),'ranking_seconds':meta.get('ranking_seconds',0),'fallbacks':meta.get('fallbacks',0),'stop_reason':meta.get('stop_reason'),'attempts':meta['attempts']}
    def cmp(a,b):return 'IMPROVED' if tuple(out[b]['objective_vector'])<tuple(out[a]['objective_vector']) else 'REGRESSED' if tuple(out[b]['objective_vector'])>tuple(out[a]['objective_vector']) else 'TIED'
    return {'status':'SAFETY_TIMEOUT' if any(x['stop_reason']=='safety_timeout' for x in out.values()) else 'VERIFIED','arms':out,'comparisons':{a:cmp(a,'neural_topk') for a in out if a!='neural_topk'},'execution_order':arms}

def summarize(results):
    valid=[r for r in results if r['status']=='VERIFIED'];names=sorted({k for r in valid for k in r['arms']});s={}
    for k in names:
        vals=[r['arms'][k] for r in valid if k in r['arms']];s[k]={'cases':len(vals),'served':sum(x['served_count'] for x in vals),'unserved':sum(x['unserved_count'] for x in vals),'all_served_cases':sum(x.get('all_served',False) for x in vals),'total_travel_seconds':sum(x['total_travel_seconds'] for x in vals),'seconds':sum(x['algorithm_seconds'] for x in vals),'ranking_seconds':sum(x['ranking_seconds'] for x in vals),'evaluations':sum(x['evaluations'] for x in vals) if all(x['evaluations'] is not None for x in vals) else None}
    return {'gate_pass':bool(results) and len(valid)==len(results),'status_counts':dict(Counter(r['status'] for r in results)),'arms':s,'neural_vs':{k:dict(Counter(r['comparisons'][k] for r in valid if k in r['comparisons'])) for k in names if k!='neural_topk'},'note':'Correctness gate only. Count cap not equal actual work; legacy arm only wall mode. No superiority claim or EU evaluation.'}

def run(root,rid,scope,mode,limit,seed,topk,steps,model_run_id=None):
    from app import rollout_teacher as rt, portfolio as pf
    is_portfolio=scope.startswith('portfolio_')
    if is_portfolio and mode!='evaluations':raise ValueError('portfolio requires evaluation count mode')
    is_rollout=is_portfolio or scope.startswith('rollout_');is_control=scope in ('controlled','rollout_controlled');is_train=scope in ('train','rollout_train')
    protocol=pf.PROTOCOL if is_portfolio else rt.PROTOCOL if is_rollout else PROTOCOL
    root=Path(root).resolve();d=folder(root,rid);d.mkdir(parents=True,exist_ok=True);results=[];total=0
    cfg={'version':VERSION,'protocol':protocol,'feature_version':nf.FEATURE_VERSION,'scope':scope,'budget_mode':mode,'limit':limit,'seed':seed,'topk':topk,'steps':steps,'model_run_id':model_run_id,'holdout_accessed':False,'teacher':'verified v0.4.3 historical assignment; interleaved route prefix pairwise imitation; no counterfactual labels','search':'cached-capacity constructive search, fixed max 8 starts; dynamic graph top-K with fallback; shared route elimination for flagged cases','platform':platform.platform()}
    def status(phase,done,**kw):dp.atomic(d/'status.json',{'run_id':rid,'config':cfg,'phase':phase,'done':done,'processed':len(results),'total':total,'results':results,**kw})
    def log(kind,x):journal.append(root,kind,x,run_id=rid,version=VERSION)
    try:
        from worker import graph_backend as gb, graph_weights as gw
        cfg.update(gb.info());nr=gb.ranker()
        if scope not in SCOPES:raise ValueError('invalid scope')
        if is_rollout:cfg.update(teacher='bounded counterfactual rollout lexicographic preferences; no imitation labels',rollout_horizon=rt.HORIZON,rollout_states=rt.STATES,rollout_candidates=rt.CANDIDATES,rollout_case_cap=rt.CASE_CAP)
        if is_portfolio:cfg.update(teacher='no training; reuse hash-verified rollout model and its imitation parent',portfolio_design='four standalone arms plus four independently restarted shared-cap arms; full portfolio reuses standalone solutions',portfolio_shared_caps=pf.allocation(limit),portfolio_full_cap=4*int(limit))
        if is_control:m=None;ps=controls.fixtures();rows=[{'case_id':p['case_id'],'stops':len(p['visits']),'split':'synthetic'} for p in ps]
        else:
            m=oe.frozen_checked(root);rows=rows_for(m,scope);cfg['manifest_sha256']=m['manifest_sha256_self'];dp.atomic(d/'frozen_dataset.json',m)
        total=len(rows);cfg['planned_ids']=[r['case_id'] for r in rows];dp.atomic(d/'config.json',cfg)
        for module in (nf,ns,nr,gb,gw,ev,fe,fs,fleet_or,objective_solver,controls,rt,pf): (d/('frozen_'+Path(module.__file__).name)).write_bytes(Path(module.__file__).read_bytes())
        if cfg['backend']=='mlx-gpu':
            for source in (Path(__file__).with_name('neural_ranker.py'),Path(__file__).resolve().parents[1]/'scripts/graph_jax_reference.py'):
                (d/('frozen_'+source.name)).write_bytes(source.read_bytes())
        (d/'frozen_neural_experiment.py').write_bytes(Path(__file__).read_bytes());log('neural_started',cfg);status('running',False)
        imitation=None
        if is_train or is_control:
            if is_rollout:(d/'rollout_labels').mkdir()
            if scope=='rollout_train':
                _,parent=model_load(root,model_run_id,m);dp.atomic(d/'source_imitation_manifest.json',parent)
                if parent['seed']!=seed or parent['steps']!=steps:raise ValueError('match imitation seed and training steps for rollout comparison')
            examples=[];rng=random.Random(seed);start=time.perf_counter()
            for i,row in enumerate(rows):
                if m:p,h=load(root,m,row)
                else:p=ps[i];h=None
                ds,cs=fleet_or.supported(p)
                r={'case_id':row['case_id'],'split':row['split'],'artifact_sha256':h}
                if is_rollout:
                    ex,audit=rt.collect(p,ds,cs,seed);audit['artifact_sha256']=h
                    dp.atomic(d/'rollout_labels'/(row['case_id']+'.json'),audit)
                    r.update(teacher_pairs=len(ex),rollout_evaluations=audit['evaluations'],rollout_states=len(audit['states']),rollout_stop_reason=audit['stop_reason'],trajectory_processed=audit['trajectory_processed'],preference_states=sum(bool(st['preferences']) for st in audit['states']),nonmyopic_preferences=rt.nonmyopic_preferences(audit))
                else:
                    s=teacher(root,m,row,p) if m else fleet_or.solve(p,1.,seed)
                    ex=nf.teacher_examples(nf.Features(p,ds,cs),s,rng);r.update(teacher_pairs=len(ex),teacher_served=ev.score(p,s)['verification']['served_count'])
                examples.extend(ex)
                if is_train:results.append(r);dp.append(d/'teacher_inventory.jsonl',r);log('neural_teacher',r);status('collecting_teacher',False)
            if scope=='rollout_controlled':
                trap=rt.coverage_fixture();ds,cs=fleet_or.supported(trap);ex,audit=rt.collect(trap,ds,cs,seed);audit['oracle']=controls.exact(trap);first=audit['states'][0] if audit['states'] else {}
                audit['oracle_gate_pass']=any([1,0] in x['preferences'] for x in audit['states']) and min((b['vector'] for b in first.get('branches',[])),default=None)==audit['oracle']['vector']
                dp.atomic(d/'rollout_labels'/'coverage_trap.json',audit);dp.atomic(d/'coverage_trap_input.json',trap)
                if not audit['oracle_gate_pass']:raise ValueError('counterfactual coverage trap failed')
                examples.extend(ex)
            if not examples:raise ValueError('teacher produced no pairwise labels')
            # Store exact teacher pairs for reproducibility, not raw matrix. No data transmitted outside local worker.
            np.savez_compressed(d/'teacher_pairs.npz',**{f'a{i}':np.stack(x) for i,x in enumerate(zip(*examples))})
            teacher_seconds=time.perf_counter()-start;status('training',False);t=time.perf_counter();params,opt,hist=nr.train(examples,steps,seed);train_seconds=time.perf_counter()-t;dp.atomic(d/'training_history.json',hist)
            gb.save(d/'checkpoint',params,opt)
            md={'protocol':protocol,'feature_version':nf.FEATURE_VERSION,'manifest_sha256':cfg.get('manifest_sha256'),'train_ids':cfg['planned_ids'],'checkpoint_hashes':hash_tree(d/'checkpoint'),'teacher_sha256':fs.file_hash(d/'teacher_pairs.npz'),'teacher_pairs':len(examples),'teacher_seconds':teacher_seconds,'train_seconds':train_seconds,'steps':steps,'seed':seed,'model_width':64,'backend':cfg['backend'],'checkpoint_format':cfg['checkpoint_format'],'activation':'mlx.nn.gelu_approx' if cfg['backend']=='mlx-gpu' else 'flax.linen.gelu (approximate=True)'}
            if is_rollout:md.update(imitation_run_id=model_run_id,training_design='same architecture and seed, from scratch; bounded rollout pairwise preferences',rollout_horizon=rt.HORIZON,rollout_states=rt.STATES,rollout_candidates=rt.CANDIDATES,rollout_case_cap=rt.CASE_CAP,rollout_audit_hashes=hash_tree(d/'rollout_labels'))
            dp.atomic(d/'model_manifest.json',md);log('neural_trained',md)
            if is_train:
                if oe.frozen_checked(root)['manifest_sha256_self']!=m['manifest_sha256_self']:raise ValueError('manifest changed')
                summary={'gate_pass':True,'training_cases':len(rows),'teacher_pairs':len(examples),'teacher_seconds':teacher_seconds,'train_seconds':train_seconds,'loss_history':hist,'note':'Training completed; no performance claim.'}
                if is_rollout:summary.update(rollout_evaluations=sum(r['rollout_evaluations'] for r in results),rollout_states=sum(r['rollout_states'] for r in results),cases_with_preferences=sum(r['teacher_pairs']>0 for r in results),preference_states=sum(r['preference_states'] for r in results),nonmyopic_preferences=sum(r['nonmyopic_preferences'] for r in results),teacher_stop_reasons=dict(Counter(r['rollout_stop_reason'] for r in results)))
                dp.atomic(d/'summary.json',summary);log('neural_finished',summary);status('complete',True,summary=summary);return
        else:
            params,md=model_load(root,model_run_id,m,rollout=is_rollout);dp.atomic(d/'source_model_manifest.json',md)
            if is_rollout:
                pp,parent=model_load(root,md['imitation_run_id'],m)
                if parent!=dp.read(folder(root,model_run_id)/'source_imitation_manifest.json'):raise ValueError('imitation comparator manifest changed')
                dp.atomic(d/'source_imitation_manifest.json',parent);imitation=nr.Predictor(pp);t=time.perf_counter();imitation.warm();cfg['imitation_warmup_seconds']=time.perf_counter()-t
        predict=nr.Predictor(params);t=time.perf_counter();predict.warm();warm=time.perf_counter()-t;dp.atomic(d/'inference_setup.json',{'compile_warmup_seconds':warm,'imitation_warmup_seconds':cfg.get('imitation_warmup_seconds'),'note':'one-time backend warmup excluded from per-case budgets; feature and inference time included in neural arm'})
        for i,row in enumerate(rows):
            case=d/'cases'/row['case_id'];case.mkdir(parents=True);r={'case_id':row['case_id'],'split':row['split'],'stops':row['stops']}
            try:
                if m:p,h=load(root,m,row);r['artifact_sha256']=h
                else:p=ps[i];dp.atomic(case/'synthetic_input.json',p)
                r.update(compare_case(p,case,mode,limit,seed,topk,predict,i,row.get('fleet_feasibility_status'),imitation))
                if is_portfolio:
                    r['portfolio_full']=pf.recommend(p,case,r['arms'],{a:int(limit) for a in pf.ARMS},case/'portfolio_full')
                    r['shared_arms'],r['portfolio_shared']=pf.shared_search(p,case/'portfolio_shared',limit,seed,topk,predict,imitation,i,verify_trace,row.get('fleet_feasibility_status'))
                    if r['portfolio_shared']['status']!='VERIFIED' or r['portfolio_full']['status']!='VERIFIED':r['status']='SAFETY_TIMEOUT'
                if not m:r['oracle']=controls.exact(p);r['oracle_matches']={k:v['objective_vector']==r['oracle']['vector'] for k,v in r['arms'].items()}
            except Exception as e:r.update(status='CASE_ERROR',error=str(e));(case/'traceback.txt').write_text(traceback.format_exc())
            results.append(r);dp.atomic(case/'result.json',r);dp.append(d/'case_results.jsonl',r);log('neural_case',r);status('evaluating',False)
        if m and oe.frozen_checked(root)['manifest_sha256_self']!=m['manifest_sha256_self']:raise ValueError('manifest changed')
        summary=summarize(results);summary['compile_warmup_seconds']=warm
        if imitation is not None:
            summary['imitation_warmup_seconds']=cfg['imitation_warmup_seconds']
            matched=[r for r in results if r['status']=='VERIFIED' and r['arms']['imitation_topk']['unserved_count']==r['arms']['neural_topk']['unserved_count'] and (len(r['arms']['neural_topk']['objective_vector'])==2 or r['arms']['imitation_topk']['used_vehicle_count']==r['arms']['neural_topk']['used_vehicle_count'])]
            summary['same_higher_priority_travel']={'cases':len(matched),'imitation_seconds':sum(r['arms']['imitation_topk']['total_travel_seconds'] for r in matched),'rollout_seconds':sum(r['arms']['neural_topk']['total_travel_seconds'] for r in matched),'note':'Equal higher-priority objective values, not necessarily identical visit sets.'}
            summary['comparison_design']='Same model architecture, initialization seed, training steps, OR search, evaluation cap and per-case seed. Teacher source, trajectory distribution and number of distinct pairs differ.'
        if is_portfolio:
            summary['portfolio']=pf.summarize(results);summary['gate_pass']=summary['gate_pass'] and summary['portfolio']['gate_pass']
        if is_control:summary['oracle_matches']={a:sum(bool(r.get('oracle_matches',{}).get(a)) for r in results) for a in ns.ARMS};summary['oracle_gate_pass']=all(summary['oracle_matches'][a]==len(rows) for a in ns.ARMS)
        if scope=='rollout_controlled':summary['coverage_trap_oracle_pass']=True
        dp.atomic(d/'summary.json',summary);log('neural_finished',summary|{'human_review':'pending'});status('complete' if summary['gate_pass'] and summary.get('oracle_gate_pass',True) else 'blocked',True,summary=summary)
    except Exception as e:
        (d/'traceback.txt').write_text(traceback.format_exc());log('neural_failed',{'error':str(e)});status('failed',True,error=str(e))
