"""Paired local-search experiment on the immutable NA development cohort."""
import re,time,traceback
from pathlib import Path
from collections import Counter
from app import dataset_profile as dp, fleet_experiment as fe, fleet_selection as fs, fleet_schema, fleet_verify, fleet_or, journal, objective_experiment as oe, objective_eval as ev, objective_controls as controls, local_search as ls
PROTOCOL='counted-route-replay-paired-v1'
SCOPES=('controlled','regression','na_validation','na_development')
REGRESSION_ID='pb-0188'
V06=dp.read(Path(__file__).with_name('local_reference_v06.json'))

def folder(root,rid):
    if not re.fullmatch('[0-9a-f]{12}',rid):raise ValueError('invalid local search run id')
    return Path(root)/'local_runs'/rid

def readiness(root):return oe.readiness(root)

def rows_for(m,scope):
    if scope=='regression':
        rows=[r for r in oe.rows_for(m,'na_development') if r['case_id']==REGRESSION_ID]
        if len(rows)!=1:raise ValueError('regression case absent from frozen NA cohort')
        return rows
    return oe.rows_for(m,scope)

def historical_v06(root,m,row,p,case):
    if m['manifest_sha256_self']!=V06['manifest_sha256_self']:return {'status':'different_manifest'}
    expected=V06['cases'].get(row['case_id'])
    if not expected:return {'status':'not_in_reference'}
    source=oe.folder(root,V06['run_id'])/'cases'/row['case_id']
    if not source.is_dir():return {'status':'reference_files_missing'}
    values={}
    for name,h in expected.items():
        f=source/(name+'.json')
        if not f.is_file() or fs.file_hash(f)!=h:raise ValueError('v0.6 reference hash mismatch: '+name)
        sol=dp.read(f);sc=ev.score(p,sol);dp.atomic(case/('historical_v06_'+name+'_verification.json'),sc)
        values[name]={'vector':sc['vector'],'algorithm_seconds':sol['meta']['algorithm_seconds']}
    return {'status':'replayed','run_id':V06['run_id'],'scores':values}

def metrics(sc,sol):
    v=sc['verification'];meta=sol['meta'];return {k:v[k] for k in ('served_count','unserved_count','used_vehicle_count','total_travel_seconds','all_served')}|{k:meta[k] for k in ('objective_vector','algorithm_seconds','evaluations','attempts','stop_reason','initial_objective','accepted_moves','budget_mode','budget_limit')}

def validate_trace(sc,sol,mode,limit):
    meta=sol['meta'];tr=meta['incumbent_trace'];vectors=[tuple(x['objective_vector']) for x in tr]
    if not tr or vectors[-1]!=tuple(sc['vector']) or any(y>x for x,y in zip(vectors,vectors[1:])):raise ValueError('nonmonotone or inconsistent incumbent trace')
    if any(y['evaluations']<x['evaluations'] or y['elapsed_seconds']<x['elapsed_seconds'] for x,y in zip(tr,tr[1:])):raise ValueError('nonmonotone trace budget')
    if tuple(sc['vector'])>tuple(meta['initial_objective']):raise ValueError('initial incumbent lost')
    if mode=='evaluations' and meta['evaluations']>limit:raise ValueError('evaluation budget exceeded')
    if tr[-1]['evaluations']>meta['evaluations']:raise ValueError('trace exceeds recorded evaluations')

def pair(p,case,mode,limit,seed,reverse=False,oracle=None,proof=None):
    outputs={};methods=[('reference',False),('local_search',True)]
    for name,local in (reversed(methods) if reverse else methods):
        sol=ls.solve(p,mode,limit,seed,local=local);dp.atomic(case/(name+'_solution.json'),sol);sc=ev.score(p,sol);dp.atomic(case/(name+'_verification.json'),sc)
        validate_trace(sc,sol,mode,limit)
        if proof=='PROVEN_INFEASIBLE' and sc['verification']['all_served']:raise ValueError('proof contradiction: '+name)
        outputs[name]=(sc,sol)
    a,sa=outputs['reference'];b,sb=outputs['local_search'];result={'status':'VERIFIED_PAIR','priority':b['priority'],'comparison':ev.compare(a,b),'reference':metrics(a,sa),'local_search':metrics(b,sb),'execution_order':['local_search','reference'] if reverse else ['reference','local_search']}
    if mode=='evaluations' and any(s['meta']['stop_reason']=='safety_timeout' for _,s in outputs.values()):result['status']='SAFETY_TIMEOUT'
    if oracle is not None:
        result['oracle']=oracle;result['oracle_match']=b['vector']==oracle['vector'];result['reference_oracle_match']=a['vector']==oracle['vector']
        if not result['oracle_match']:result['status']='CONTROL_FAILED'
    return result

def summarize(results):
    valid=[r for r in results if r['status']=='VERIFIED_PAIR'];groups={}
    for name,rs in [('all',valid),('fleet_flag_true',[r for r in valid if r['minimize_vehicles']]),('fleet_flag_false',[r for r in valid if not r['minimize_vehicles']]),('na_train',[r for r in valid if r.get('split')=='na_train']),('na_validation',[r for r in valid if r.get('split')=='na_validation'])]:
        groups[name]={'pairs':len(rs),'comparison_counts':dict(Counter(r['comparison'] for r in rs)),'reference_served':sum(r['reference']['served_count'] for r in rs),'local_search_served':sum(r['local_search']['served_count'] for r in rs),'total_visits':sum(r['stops'] for r in rs),'reference_seconds':sum(r['reference']['algorithm_seconds'] for r in rs),'local_search_seconds':sum(r['local_search']['algorithm_seconds'] for r in rs),'reference_evaluations':sum(r['reference']['evaluations'] for r in rs),'local_search_evaluations':sum(r['local_search']['evaluations'] for r in rs),'accepted_moves':dict(sum((Counter(r['local_search']['accepted_moves']) for r in rs),Counter()))}
    by_seed={str(s):dict(Counter(r['comparison'] for r in valid if r['seed']==s)) for s in sorted({r['seed'] for r in results})}
    return {'status_counts':dict(Counter(r['status'] for r in results)),'verified_pairs':len(valid),'pair_count':len(results),'gate_pass':bool(results) and len(valid)==len(results),'groups':groups,'by_seed':by_seed,'note':'Gate is correctness, not superiority. Counted reference is a new matched implementation, not identical to v0.6. Budget caps, not guaranteed equal work; safety timeout invalidates count comparison. EU unused.'}

def run(root,rid,scope,mode,limit,seeds):
    root=Path(root);dest=folder(root,rid);dest.mkdir(parents=True,exist_ok=True);results=[];total=0
    cfg={'version':journal.VERSION,'protocol':PROTOCOL,'scope':scope,'budget_mode':mode,'budget_limit_per_arm':limit,'seeds':seeds,'algorithms':[ls.REFERENCE,ls.ALGORITHM],'holdout_accessed':False,'objective':'lexicographic unserved, optionally vehicles, travel','comparison':'same counted route kernel; reference <=8 constructive starts; candidate coverage-first construction then local; independent verification inside timed search; alternating arm order','safety_seconds':180,'evaluation_definition':'one attempted route feasibility/cost replay; independent full-solution verification timed but not counted'}
    def status(phase,done,**kw):dp.atomic(dest/'status.json',{'run_id':rid,'phase':phase,'done':done,'config':cfg,'processed':len(results),'total':total,'results':results,**kw})
    try:
        if scope not in SCOPES or mode not in ('wall','evaluations') or not seeds or len(set(seeds))!=len(seeds):raise ValueError('invalid experiment config')
        if scope=='controlled':
            ps=controls.fixtures();rows=[{'case_id':p['case_id'],'split':'synthetic','stops':len(p['visits'])} for p in ps];m=None
        else:
            m=oe.frozen_checked(root);rows=rows_for(m,scope);cfg['manifest_sha256_self']=m['manifest_sha256_self'];cfg['source_run_id']=m['source_run_id'];dp.atomic(dest/'frozen_dataset.json',m)
            if not rows:raise ValueError('empty frozen scope')
        total=len(rows)*len(seeds);cfg['planned_ids']=[r['case_id'] for r in rows];dp.atomic(dest/'config.json',cfg)
        for module in (fleet_or,fleet_verify,fleet_schema,fe,fs,ev,ls,controls,oe): (dest/('frozen_'+Path(module.__file__).name)).write_bytes(Path(module.__file__).read_bytes())
        (dest/'frozen_local_reference_v06.json').write_bytes(Path(__file__).with_name('local_reference_v06.json').read_bytes());(dest/'frozen_local_experiment.py').write_bytes(Path(__file__).read_bytes());journal.append(root,'local_started',cfg,run_id=rid);status('running',False)
        for i,row in enumerate(rows):
            for j,seed in enumerate(seeds):
                t=time.perf_counter();case=dest/'cases'/row['case_id']/str(seed);case.mkdir(parents=True);r={k:row[k] for k in ('case_id','split','stops')}|{'seed':seed};stage='input'
                try:
                    if m:
                        p,h=fe.load_case(root,m['source_profile_id'],row)
                        if h!=row['artifact_sha256']:raise ValueError('frozen artifact hash mismatch')
                        r['artifact_sha256']=h;r['historical_v043']=oe.historical(root,m,row,p,case);r['historical_v06']=historical_v06(root,m,row,p,case);oracle=None
                    else:p=ps[i];dp.atomic(case/'synthetic_input.json',p);oracle=controls.exact(p)
                    r['minimize_vehicles']=p['source_objective']['minimize_vehicles'];stage='pair';r.update(pair(p,case,mode,limit,seed,reverse=bool((i+j)%2),oracle=oracle,proof=row.get('fleet_feasibility_status')))
                except Exception as e:r.update(status='INPUT_ERROR' if stage=='input' else 'PAIR_ERROR',error=str(e));(case/'traceback.txt').write_text(traceback.format_exc())
                if r.get('historical_v06',{}).get('status')=='replayed' and 'local_search' in r:
                    v=tuple(r['local_search']['objective_vector']);r['vs_historical_v06']={k:'IMPROVED' if v<tuple(x['vector']) else 'REGRESSED' if v>tuple(x['vector']) else 'TIED' for k,x in r['historical_v06']['scores'].items()}
                r['wall_seconds']=time.perf_counter()-t;dp.atomic(case/'result.json',r);dp.append(dest/'case_results.jsonl',r);results.append(r);journal.append(root,'local_case',r,run_id=rid);status('running',False)
        if m and oe.frozen_checked(root)['manifest_sha256_self']!=m['manifest_sha256_self']:raise ValueError('frozen manifest changed during run')
        summary=summarize(results);dp.atomic(dest/'summary.json',summary);journal.append(root,'local_finished',summary|{'human_review':'pending'},run_id=rid);status('complete' if summary['gate_pass'] else 'blocked',True,summary=summary)
    except Exception as e:
        (dest/'traceback.txt').write_text(traceback.format_exc());journal.append(root,'local_failed',{'error':str(e)},run_id=rid);status('failed',True,error=str(e))

def recover(root):
    for p in (Path(root)/'local_runs').glob('*/status.json'):
        s=dp.read(p)
        if not s.get('done'):
            s.update(phase='interrupted',done=True,error='API restarted; partial results retained. Start a new run.');dp.atomic(p,s);journal.append(root,'local_interrupted',{'processed':s.get('processed',0)},run_id=p.parent.name,key='local-interrupted:'+p.parent.name)
