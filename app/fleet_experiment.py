"""Exploratory OR protocol using the exact v0.4.2 audited candidate pool.
No data downloads or mutation, no final holdout selection.
"""
import gzip,hashlib,json,time,traceback
from pathlib import Path
from app import dataset_profile as dp, fleet_schema,journal,fleet_or,fleet_verify

BASELINE=Path(__file__).with_name('fleet_baseline_v042.json')

def baseline():return dp.read(BASELINE)

def folder(root,rid):
    import re
    if not re.fullmatch('[0-9a-f]{12}',rid):raise ValueError('invalid fleet run id')
    return Path(root)/'fleet_runs'/rid

def plan(scope):
    rows=baseline()['rows']
    if scope=='all':return rows
    if scope!='smoke':raise ValueError('unknown scope')
    # Fixed minimum-size case per region and size band, no solution-based filtering.
    buckets={}
    for r in sorted(rows,key=lambda x:(x['stops'],x['case_id'])):buckets.setdefault((r['region'],r['size_band']),r)
    return [buckets[k] for k in sorted(buckets)]

def readiness(root):
    b=baseline(); results=[]
    for path in sorted((Path(root)/'dataset_profiles').glob('*/status.json')):
        try:
            s=dp.read(path);p=dp.read(path.parent/'dataset_profile.json')
            if s.get('phase')!='complete' or not p.get('coverage_complete') or p.get('revision')!=b['revision'] or p.get('manifest_sha256')!=b['manifest_sha256']:continue
            found=sum((path.parent/'fleet_cases'/f"{r['case_id']}.json.gz").is_file() for r in b['rows'])
            results.append({'profile_id':path.parent.name,'files_present':found,'expected':len(b['rows']),'ready':found==len(b['rows']),'note':'Presence only; hashes and semantic contract are checked at execution.'})
        except (OSError,ValueError,KeyError):continue
    return {'baseline_profile_id':b['profile_id'],'candidate_count':len(b['rows']),'profiles':results,'ready':any(x['ready'] for x in results),'note':'Use existing v0.4.2 profile. If absent, run full dataset profile once with the pinned revision. No legacy dataset required.'}

def load_case(root,pid,row):
    b=baseline(); path=dp.profile_dir(root,pid)/'fleet_cases'/f"{row['case_id']}.json.gz"
    with path.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
    if pid==b['profile_id'] and h!=row['fleet_artifact_sha256']:raise ValueError('v0.4.2 compressed artifact hash mismatch')
    with gzip.open(path,'rt',encoding='utf-8') as f:p=json.load(f)
    if p.get('schema_version')!=fleet_schema.VERSION or p.get('case_id')!=row['case_id']:raise ValueError('fleet schema/identity mismatch')
    provenance=p.get('provenance',{})
    if provenance.get('raw_sha256')!=row['raw_sha256'] or provenance.get('revision')!=b['revision']:raise ValueError('raw provenance mismatch')
    if fleet_schema.digest(fleet_schema.restore(p))!=row['fleet_source_canonical_sha256']:raise ValueError('canonical source hash mismatch')
    return p,h

def run(root,rid,pid,scope,budget,seed):
    root=Path(root); dest=folder(root,rid); dest.mkdir(parents=True,exist_ok=True); results=[]; rows=plan(scope)
    cfg={'version':journal.VERSION,'profile_id':pid,'baseline_profile_id':baseline()['profile_id'],'scope':scope,'budget_seconds':budget,'seed':seed,'planned_cases':rows,'algorithm':fleet_or.ALGORITHM,'protocol':'exploratory baseline only; no final holdout; coverage then travel; fleet objective not optimized'}
    def log(kind,payload):journal.append(root,kind,payload,run_id=rid)
    def status(phase,done,**extra):dp.atomic(dest/'status.json',{'run_id':rid,'phase':phase,'done':done,'config':cfg,'processed':len(results),'total':len(rows),'results':results,**extra})
    try:
        dp.atomic(dest/'config.json',cfg);dp.atomic(dest/'baseline_profile.json',baseline());
        for module in (fleet_or,fleet_verify,fleet_schema): (dest/('frozen_'+Path(module.__file__).name)).write_bytes(Path(module.__file__).read_bytes())
        (dest/'frozen_fleet_experiment.py').write_bytes(Path(__file__).read_bytes())
        log('fleet_baseline_started',cfg);status('running',False)
        for row in rows:
            t=time.perf_counter();r={k:row[k] for k in ('case_id','region','raw_type','stops','vehicles','fleet_feasibility_status')}; case=dest/'cases'/row['case_id'];case.mkdir(parents=True,exist_ok=True)
            stage='load'
            try:
                p,h=load_case(root,pid,row);r['artifact_sha256']=h;r['input_seconds']=time.perf_counter()-t
                stage='support';q=time.perf_counter();ds,cs=fleet_or.supported(p);r['support_seconds']=time.perf_counter()-q
                stage='solve';s=fleet_or.construct(p,budget,seed,ds,cs);dp.atomic(case/'solution.json',s)
                stage='verify';q=time.perf_counter();v=fleet_verify.verify(p,s);r['verify_seconds']=time.perf_counter()-q;dp.atomic(case/'verification.json',v)
                r.update({k:v[k] for k in ('served_count','unserved_count','used_vehicle_count','total_travel_seconds','all_served')});r.update(verified=v['feasible'],algorithm_seconds=s['meta']['algorithm_seconds'],budget_seconds=budget,within_budget=s['meta']['algorithm_seconds']<=budget,status='VERIFIED_ALL_SERVED' if v['feasible'] and v['all_served'] else 'VERIFIED_PARTIAL' if v['feasible'] and v['served_count'] else 'VERIFIED_EMPTY' if v['feasible'] else 'VERIFIER_REJECTED')
                if r['fleet_feasibility_status']=='PROVEN_INFEASIBLE' and v['all_served']:r['status']='PROOF_CONTRADICTION';r['verified']=False
            except Exception as e:
                r.update(status={'load':'INPUT_ERROR','support':'UNSUPPORTED','solve':'SOLVER_ERROR','verify':'VERIFIER_ERROR'}[stage],error=str(e) or type(e).__name__);(case/'traceback.txt').write_text(traceback.format_exc())
            r['wall_seconds']=time.perf_counter()-t;dp.atomic(case/'result.json',r);dp.append(dest/'case_results.jsonl',r);results.append(r);log('fleet_baseline_case',r);status('running',False)
        from collections import Counter
        summary={'status_counts':dict(Counter(r['status'] for r in results)),'verified_nonempty':sum(r.get('verified',False) and r.get('served_count',0)>0 for r in results),'verified_all_served':sum(r.get('verified',False) and r.get('all_served',False) for r in results),'budget_pass':sum(r.get('within_budget',False) for r in results),'case_count':len(results),'total_wall_seconds':sum(r['wall_seconds'] for r in results),'next_direction':'Review per-case feasibility, coverage, runtime and support before v0.5. These are exploratory results; freeze a new evaluation protocol before model comparison.'}
        dp.atomic(dest/'summary.json',summary);log('fleet_baseline_finished',summary|{'human_review':'pending'});status('complete',True,summary=summary)
    except Exception as e:
        (dest/'traceback.txt').write_text(traceback.format_exc());log('fleet_baseline_failed',{'error':str(e)});status('failed',True,error=str(e))

def recover(root):
    for path in (Path(root)/'fleet_runs').glob('*/status.json'):
        s=dp.read(path)
        if not s.get('done'):
            journal.append(root,'fleet_baseline_interrupted',{'last_status':s['phase'],'processed':s.get('processed',0)},run_id=path.parent.name,key='fleet-interrupted:'+path.parent.name)
            s.update(phase='interrupted',done=True,error='API restarted; partial evidence retained. Start a new run.');dp.atomic(path,s)
