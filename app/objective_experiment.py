"""Frozen-cohort paired comparison. Never reads EU cases or modifies the manifest."""
import re,time,traceback
from pathlib import Path
from collections import Counter
from app import dataset_profile as dp, fleet_selection as fs, fleet_experiment as fe, fleet_or, fleet_schema, fleet_verify, journal, objective_eval as ev, objective_solver as solver, objective_controls as controls

PROTOCOL='objective-b-paired-v1'
SCOPES=('controlled','na_validation','na_development')


def folder(root,rid):
    if not re.fullmatch('[0-9a-f]{12}',rid):raise ValueError('invalid objective run id')
    return Path(root)/'objective_runs'/rid


def frozen_checked(root):
    m=fs.frozen(root)
    if not m or m.get('status')!='FROZEN_EXPLORATORY' or not m.get('gate_pass'):raise ValueError('v0.5 dataset freeze required')
    plan=fs.plan()
    if any(m.get(k)!=plan[k] for k in ('plan_sha256','revision','manifest_sha256')):raise ValueError('frozen assignment/provenance mismatch')
    if len(m['rows'])!=len(plan['rows']):raise ValueError('frozen row count mismatch')
    for a,b in zip(plan['rows'],m['rows']):
        if a!={k:b.get(k) for k in a} or b['disposition'] not in ('INCLUDED','EXCLUDED_UNSUPPORTED'):raise ValueError('frozen row mismatch')
    splits={s:[r['case_id'] for r in m['rows'] if r['split']==s and r['disposition']=='INCLUDED'] for s in ('na_train','na_validation','eu_holdout')}
    if splits!=m['splits']:raise ValueError('frozen split mismatch')
    return m


def rows_for(m,scope):
    if scope=='na_validation': allowed={'na_validation'}
    elif scope=='na_development': allowed={'na_train','na_validation'}
    else:raise ValueError('invalid real-data scope')
    return [r for r in m['rows'] if r['split'] in allowed and r['disposition']=='INCLUDED']


def readiness(root):
    try:
        m=frozen_checked(root)
        rows=rows_for(m,'na_development'); present=sum((Path(root)/r['source_path']).is_file() for r in rows)
        return {'ready':present==len(rows),'manifest_sha256':m['manifest_sha256_self'],'counts':{k:len(v) for k,v in m['splits'].items()},'na_files_present':present,'na_expected':len(rows),'source_run_id':m['source_run_id'],'note':'Presence and manifest check only. Real cases checked at execution. EU not read.'}
    except (OSError,ValueError,KeyError,TypeError) as e:return {'ready':False,'error':str(e)}


def metrics(sc,sol):
    v=sc['verification'];meta=sol['meta']
    return {k:v[k] for k in ('served_count','unserved_count','used_vehicle_count','total_travel_seconds','all_served')}|{'objective_vector':sc['vector'],'algorithm_seconds':meta['algorithm_seconds'],'attempts':meta['attempts'],'insertion_trials':meta['insertion_trials'],'time_limit_reached':meta['time_limit_reached'],'budget_seconds':meta['budget_seconds'],'within_budget':meta['algorithm_seconds']<=meta['budget_seconds']}


def pair(p,case,budget,seed,reverse=False,oracle=None,proof=None):
    ds,cs=fleet_or.supported(p); outputs={}
    methods=[('baseline',fleet_or),('objective_b',solver)]
    for name,module in (reversed(methods) if reverse else methods):
        sol=module.construct(p,budget,seed,ds,cs);dp.atomic(case/(name+'_solution.json'),sol)
        sc=ev.score(p,sol);dp.atomic(case/(name+'_verification.json'),sc)
        if proof=='PROVEN_INFEASIBLE' and sc['verification']['all_served']:raise ValueError('proof contradiction: '+name)
        outputs[name]=(sc,sol)
    a,sa=outputs['baseline'];b,sb=outputs['objective_b'];r={'status':'VERIFIED_PAIR','priority':b['priority'],'comparison':ev.compare(a,b),'baseline':metrics(a,sa),'objective_b':metrics(b,sb),'execution_order':['objective_b','baseline'] if reverse else ['baseline','objective_b']}
    # Verify the last incumbent trace against independent scoring, if present.
    trace=sb['meta']['incumbent_trace']
    if trace and trace[-1]['objective_vector']!=b['vector']:raise ValueError('candidate trace differs from independent score')
    if oracle is not None:
        r['oracle']=oracle;r['oracle_match']=b['vector']==oracle['vector'];r['baseline_oracle_match']=a['vector']==oracle['vector']
        if not r['oracle_match']:r['status']='CONTROL_FAILED'
    return r


def historical(root,m,row,p,case):
    old=fe.folder(root,m['source_run_id'])/'cases'/row['case_id']
    for name in ('result','solution','verification'):
        if fs.file_hash(old/(name+'.json'))!=row[name+'_sha256']:raise ValueError('frozen historical evidence hash mismatch: '+name)
    solution=dp.read(old/'solution.json');sc=ev.score(p,solution)
    if sc['verification']!=dp.read(old/'verification.json'):raise ValueError('historical replay mismatch')
    dp.atomic(case/'historical_verification.json',sc)
    return metrics(sc,solution)


def summarize(results):
    valid=[r for r in results if r['status']=='VERIFIED_PAIR']; groups={}
    for name,rs in [('all',valid),('fleet_flag_true',[r for r in valid if r['minimize_vehicles']]),('fleet_flag_false',[r for r in valid if not r['minimize_vehicles']]),('na_train',[r for r in valid if r.get('split')=='na_train']),('na_validation',[r for r in valid if r.get('split')=='na_validation'])]:
        groups[name]={'pairs':len(rs),'comparison_counts':dict(Counter(r['comparison'] for r in rs)),'baseline_served':sum(r['baseline']['served_count'] for r in rs),'objective_b_served':sum(r['objective_b']['served_count'] for r in rs),'total_visits':sum(r['stops'] for r in rs),'baseline_seconds':sum(r['baseline']['algorithm_seconds'] for r in rs),'objective_b_seconds':sum(r['objective_b']['algorithm_seconds'] for r in rs)}
    return {'status_counts':dict(Counter(r['status'] for r in results)),'verified_pairs':len(valid),'case_count':len(results),'gate_pass':bool(results) and len(valid)==len(results),'groups':groups,'note':'Paired, equal per-arm budget and eight starts. Heuristic, not proof of optimality. No aggregate travel comparison across differing coverage. Single seed; EU unused.'}


def run(root,rid,scope,budget,seed):
    root=Path(root);dest=folder(root,rid);dest.mkdir(parents=True,exist_ok=True);results=[];total=0
    cfg={'version':journal.VERSION,'protocol':PROTOCOL,'scope':scope,'budget_seconds_per_arm':budget,'seed':seed,'algorithms':[fleet_or.ALGORITHM,solver.ALGORITHM],'max_starts_per_arm':8,'holdout_accessed':False,'objective':'lexicographic unserved, optionally vehicles, travel','comparison':'fresh baseline vs B, historical baseline separately; alternating execution order'}
    def status(phase,done,**kw):dp.atomic(dest/'status.json',{'run_id':rid,'phase':phase,'done':done,'config':cfg,'processed':len(results),'total':total,'results':results,**kw})
    try:
        if scope not in SCOPES:raise ValueError('invalid scope')
        if scope=='controlled': ps=controls.fixtures();rows=[{'case_id':p['case_id'],'split':'synthetic','stops':len(p['visits'])} for p in ps];m=None
        else:
            m=frozen_checked(root);rows=rows_for(m,scope);cfg['manifest_sha256_self']=m['manifest_sha256_self'];cfg['source_run_id']=m['source_run_id'];dp.atomic(dest/'frozen_dataset.json',m)
            if not rows:raise ValueError('empty frozen scope')
        total=len(rows);cfg['planned_ids']=[r['case_id'] for r in rows];dp.atomic(dest/'config.json',cfg)
        for module in (fleet_or,fleet_verify,fleet_schema,fe,fs,ev,solver,controls): (dest/('frozen_'+Path(module.__file__).name)).write_bytes(Path(module.__file__).read_bytes())
        (dest/'frozen_objective_experiment.py').write_bytes(Path(__file__).read_bytes());journal.append(root,'objective_started',cfg,run_id=rid);status('running',False)
        for i,row in enumerate(rows):
            t=time.perf_counter();case=dest/'cases'/row['case_id'];case.mkdir(parents=True);r={k:row[k] for k in ('case_id','split','stops')};stage='input'
            try:
                if m:
                    p,h=fe.load_case(root,m['source_profile_id'],row)
                    if h!=row['artifact_sha256']:raise ValueError('frozen artifact hash mismatch')
                    r['artifact_sha256']=h;r['historical_baseline']=historical(root,m,row,p,case);oracle=None
                else:
                    p=ps[i];dp.atomic(case/'synthetic_input.json',p);oracle=controls.exact(p)
                r['minimize_vehicles']=p['source_objective']['minimize_vehicles'];stage='pair';r.update(pair(p,case,budget,seed,reverse=bool(i%2),oracle=oracle,proof=row.get('fleet_feasibility_status')))
            except Exception as e:r.update(status='INPUT_ERROR' if stage=='input' else 'PAIR_ERROR',error=str(e));(case/'traceback.txt').write_text(traceback.format_exc())
            r['wall_seconds']=time.perf_counter()-t;dp.atomic(case/'result.json',r);dp.append(dest/'case_results.jsonl',r);results.append(r);journal.append(root,'objective_case',r,run_id=rid);status('running',False)
        if m and frozen_checked(root)['manifest_sha256_self']!=m['manifest_sha256_self']:raise ValueError('frozen manifest changed during run')
        summary=summarize(results);dp.atomic(dest/'summary.json',summary);journal.append(root,'objective_finished',summary|{'human_review':'pending'},run_id=rid);status('complete' if summary['gate_pass'] else 'blocked',True,summary=summary)
    except Exception as e:
        (dest/'traceback.txt').write_text(traceback.format_exc());journal.append(root,'objective_failed',{'error':str(e)},run_id=rid);status('failed',True,error=str(e))


def recover(root):
    for p in (Path(root)/'objective_runs').glob('*/status.json'):
        s=dp.read(p)
        if not s.get('done'):
            s.update(phase='interrupted',done=True,error='API restarted; partial results retained. Start a new run.');dp.atomic(p,s);journal.append(root,'objective_interrupted',{'processed':s.get('processed',0)},run_id=p.parent.name,key='objective-interrupted:'+p.parent.name)
