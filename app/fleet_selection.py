"""v0.5: outcome-independent cohort assignment, local evidence audit, explicit freeze.
No training, no mutation of normalized fleet cases, no data download.
"""
import hashlib,json,math,re,traceback,statistics
from collections import Counter,defaultdict
from pathlib import Path
from app import dataset_profile as dp, fleet_experiment as fe, fleet_or, fleet_verify, fleet_schema, journal

PROTOCOL='fleet-selection-v1'
SEED=42
BUDGET=5.0
VALIDATION_FRACTION=.2
MODULES=(fe,fleet_or,fleet_verify,fleet_schema)

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def file_hash(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def folder(root,sid):
    if not re.fullmatch(r'[0-9a-f]{12}',sid):raise ValueError('invalid selection id')
    return Path(root)/'fleet_selections'/sid

def plan():
    b=fe.baseline(); rows=b['rows']; keys=('case_id','raw_sha256','fleet_source_canonical_sha256')
    for k in keys:
        if len({r[k] for r in rows})!=len(rows):raise ValueError(f'duplicate {k}; group before splitting')
    if any(r['region'] not in ('NA','EU') for r in rows):raise ValueError('unexpected region')
    groups=defaultdict(list)
    for r in rows:
        if r['region']=='NA':groups[(r['raw_type'],r['size_band'],r['minimize_vehicles'])].append(r)
    target=round(sum(map(len,groups.values()))*VALIDATION_FRACTION)
    # Largest deficit allocation, leave at least one train case per stratum; no results used.
    allocation={g:min(len(rs)-1,math.floor(len(rs)*VALIDATION_FRACTION)) for g,rs in groups.items()}
    while sum(allocation.values())<target:
        available=[g for g in groups if allocation[g]<len(groups[g])-1]
        if not available:break
        g=min(available,key=lambda g:(-(len(groups[g])*VALIDATION_FRACTION-allocation[g]),g));allocation[g]+=1
    validation=set()
    for g,rs in groups.items():
        rs=sorted(rs,key=lambda r:(digest([PROTOCOL,SEED,r['case_id'],r['raw_sha256']]),r['case_id']))
        validation.update(r['case_id'] for r in rs[:allocation[g]])
    assigned=[dict(r,split='eu_holdout' if r['region']=='EU' else 'na_validation' if r['case_id'] in validation else 'na_train') for r in sorted(rows,key=lambda x:x['case_id'])]
    p={'protocol':PROTOCOL,'seed':SEED,'baseline_profile_id':b['profile_id'],'revision':b['revision'],'manifest_sha256':b['manifest_sha256'],'baseline_digest':digest(b),'validation_fraction':VALIDATION_FRACTION,'validation_target':target,'strata':['raw_type','size_band','minimize_vehicles'],'counts':dict(Counter(r['split'] for r in assigned)),'rows':assigned,'holdout_status':'EXPLORATORY_EXPOSED_NOT_BLIND','note':'Assignment uses metadata only. Exact duplicate IDs/raw/canonical hashes rejected; near-duplicates and repeated customers not ruled out. EU was profiled and OR-evaluated; never use EU for training/tuning, but this is not an untouched test set.'}
    return p|{'plan_sha256':digest(p)}

def validate_run(root,rid):
    f=fe.folder(root,rid);cfg=dp.read(f/'config.json');status=dp.read(f/'status.json');b=fe.baseline()
    if status.get('run_id')!=rid or status.get('phase')!='complete' or status.get('done') is not True:raise ValueError('OR run not complete')
    if cfg.get('scope')!='all' or cfg.get('planned_cases')!=b['rows']:raise ValueError('All candidate run required; smoke/partial is not sufficient')
    if cfg.get('seed')!=SEED or cfg.get('budget_seconds')!=BUDGET or cfg.get('algorithm')!=fleet_or.ALGORITHM:raise ValueError('Use 5 seconds / case, seed 42, unchanged OR baseline')
    if cfg.get('baseline_profile_id')!=b['profile_id'] or dp.read(f/'baseline_profile.json')!=b:raise ValueError('baseline mismatch')
    if status.get('config')!=cfg:raise ValueError('status/config mismatch')
    for module in MODULES:
        p=Path(module.__file__)
        if file_hash(f/('frozen_'+p.name))!=file_hash(p):raise ValueError('frozen OR source mismatch: '+p.name)
    rs=[json.loads(line) for line in (f/'case_results.jsonl').read_text().splitlines() if line.strip()]
    if len(rs)!=len(b['rows']) or {r['case_id'] for r in rs}!={r['case_id'] for r in b['rows']} or status.get('results')!=rs or status.get('processed')!=len(rs) or status.get('total')!=len(rs):raise ValueError('incomplete or inconsistent case results')
    if dp.read(f/'summary.json').get('case_count')!=len(rs):raise ValueError('summary mismatch')
    if not any(x['ready'] and x['profile_id']==cfg['profile_id'] for x in fe.readiness(root)['profiles']):raise ValueError('source profile not ready')
    return f,cfg,{r['case_id']:r for r in rs}

def available_runs(root):
    runs=[]
    for p in sorted((Path(root)/'fleet_runs').glob('*/status.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        try:
            _,cfg,_=validate_run(root,p.parent.name); runs.append({'run_id':p.parent.name,'eligible':True,'profile_id':cfg['profile_id']})
        except Exception as e:runs.append({'run_id':p.parent.name,'eligible':False,'reason':str(e) or type(e).__name__})
    return runs

def inspect_case(root,pid,f,row,result):
    cid=row['case_id'];case=f/'cases'/cid
    if dp.read(case/'result.json')!=result:raise ValueError('per-case result mismatch')
    for k in ('case_id','region','raw_type','stops','vehicles','fleet_feasibility_status'):
        if result.get(k)!=row[k]:raise ValueError('case metadata mismatch: '+k)
    p,h=fe.load_case(root,pid,row)
    if h!=result.get('artifact_sha256'):raise ValueError('run artifact hash mismatch')
    info={'artifact_sha256':h,'result_sha256':file_hash(case/'result.json'),'source_path':f'dataset_profiles/{pid}/fleet_cases/{cid}.json.gz'}
    if len(p['visits'])!=row['stops'] or len(p['fleet'])!=row['vehicles']:raise ValueError('normalized size mismatch')
    try:fleet_or.supported(p)
    except ValueError as e:
        if result['status']!='UNSUPPORTED':raise ValueError('support audit contradicts recorded result') from e
        return info|{'disposition':'EXCLUDED_UNSUPPORTED','reason':str(e),'or_status':result['status']}
    if result['status'] not in ('VERIFIED_ALL_SERVED','VERIFIED_PARTIAL','VERIFIED_EMPTY') or result.get('verified') is not True:raise ValueError('supported case needs verified OR evidence: '+str(result['status']))
    v=fleet_verify.verify(p,dp.read(case/'solution.json'))
    if not v.get('feasible') or v!=dp.read(case/'verification.json'):raise ValueError('independent replay mismatch')
    for k in ('served_count','unserved_count','used_vehicle_count','total_travel_seconds','all_served'):
        if v[k]!=result.get(k):raise ValueError('verified metric mismatch: '+k)
    expected='VERIFIED_ALL_SERVED' if v['all_served'] else 'VERIFIED_PARTIAL' if v['served_count'] else 'VERIFIED_EMPTY'
    if result['status']!=expected or (row['fleet_feasibility_status']=='PROVEN_INFEASIBLE' and v['all_served']):raise ValueError('status or infeasibility proof contradiction')
    return info|{'disposition':'INCLUDED','reason':'supported and independently replayed; no performance threshold','or_status':expected,'solution_sha256':file_hash(case/'solution.json'),'verification_sha256':file_hash(case/'verification.json')}

def summarize(rows,results):
    by=defaultdict(list)
    for r in rows:by[r['split']].append(r)
    summary={}
    for s,rs in sorted(by.items()):
        included=[r for r in rs if r['disposition']=='INCLUDED']; rr=[results[r['case_id']] for r in included]; n=sum(r['stops'] for r in included)
        summary[s]={'planned':len(rs),'included':len(included),'excluded_unsupported':sum(r['disposition']=='EXCLUDED_UNSUPPORTED' for r in rs),'blocked':sum(r['disposition']=='BLOCKED' for r in rs),'types':dict(Counter(r['raw_type'] for r in included)),'sizes':dict(Counter(r['size_band'] for r in included)),'source_fleet_flag':dict(Counter(r['minimize_vehicles'] for r in included)),'proven_all_served_infeasible':sum(r['fleet_feasibility_status']=='PROVEN_INFEASIBLE' for r in included),'or_status_counts':dict(Counter(r['status'] for r in rr)),'visits':n,'served':sum(r['served_count'] for r in rr),'within_budget':sum(r.get('within_budget',False) for r in rr),'max_stops':max((r['stops'] for r in included),default=0),'coverage_fraction':sum(r['served_count'] for r in rr)/n if n else None,'algorithm_seconds_median':statistics.median(r['algorithm_seconds'] for r in rr) if rr else None,'algorithm_seconds_max':max((r['algorithm_seconds'] for r in rr),default=None),'wall_seconds_total':sum(r['wall_seconds'] for r in rr)}
    return summary

def run(root,sid,rid):
    dest=folder(root,sid); dest.mkdir(parents=True,exist_ok=True); rows=[]
    def status(phase,done,**kw):dp.atomic(dest/'status.json',{'selection_id':sid,'run_id':rid,'phase':phase,'done':done,'processed':len(rows),**kw})
    try:
        p=plan(); f,cfg,results=validate_run(root,rid);pid=cfg['profile_id']
        dp.atomic(dest/'assignment_plan.json',p);(dest/'frozen_fleet_selection.py').write_bytes(Path(__file__).read_bytes());status('running',False,total=len(p['rows']))
        journal.append(root,'selection_started',{'source_run':rid,'plan_sha256':p['plan_sha256'],'counts':p['counts']},run_id=sid)
        for row in p['rows']:
            try:r=row|inspect_case(root,pid,f,row,results[row['case_id']])
            except Exception as e:r=row|{'disposition':'BLOCKED','reason':str(e) or type(e).__name__,'or_status':results[row['case_id']].get('status')}
            rows.append(r);dp.append(dest/'selection_cases.jsonl',r);journal.append(root,'selection_case',r,run_id=sid);status('running',False,total=len(p['rows']))
        summary=summarize(rows,results); gate=not any(r['disposition']=='BLOCKED' for r in rows) and all(summary.get(s,{}).get('included',0)>0 for s in ('na_train','na_validation','eu_holdout'))
        proposal={'protocol':PROTOCOL,'selection_id':sid,'source_run_id':rid,'source_profile_id':pid,'revision':p['revision'],'manifest_sha256':p['manifest_sha256'],'plan_sha256':p['plan_sha256'],'holdout_status':p['holdout_status'],'source_config_sha256':file_hash(f/'config.json'),'source_results_sha256':file_hash(f/'case_results.jsonl'),'gate_pass':gate,'rows':rows,'summary':summary,'next_direction':'Freeze only after human review. v0.6 implements objective B; this cohort is not a blind holdout.' if gate else 'Resolve technical blockers; do not replace hard cases with easy ones.'}
        dp.atomic(dest/'selection_proposal.json',proposal);h=file_hash(dest/'selection_proposal.json');journal.append(root,'selection_decision',{'gate_pass':gate,'proposal_sha256':h,'summary':summary,'next_direction':proposal['next_direction']},run_id=sid);status('review_required' if gate else 'blocked',True,total=len(rows),proposal_sha256=h,proposal=proposal)
    except Exception as e:
        (dest/'traceback.txt').write_text(traceback.format_exc());journal.append(root,'selection_failed',{'error':str(e)},run_id=sid);status('failed',True,error=str(e))

def frozen(root):
    p=Path(root)/'fleet_selections'/'frozen_dataset.json'
    if not p.exists():return None
    x=dp.read(p); h=x.pop('manifest_sha256_self');
    if digest(x)!=h:raise ValueError('frozen manifest digest mismatch')
    return x|{'manifest_sha256_self':h}

def freeze(root,sid,expected_sha,reviewer,rationale):
    if frozen(root):raise ValueError('a dataset is already frozen; do not silently replace the evaluation cohort')
    dest=folder(root,sid);f=dest/'selection_proposal.json';p=dp.read(f)
    if file_hash(f)!=expected_sha or not p['gate_pass'] or dp.read(dest/'status.json').get('phase')!='review_required':raise ValueError('proposal changed or gate not passed')
    if not reviewer.strip() or not rationale.strip():raise ValueError('human reviewer and rationale required')
    current=plan();
    if current['plan_sha256']!=p['plan_sha256'] or len(p['rows'])!=len(current['rows']):raise ValueError('assignment plan changed')
    source,cfg,rs=validate_run(root,p['source_run_id'])
    if file_hash(source/'config.json')!=p['source_config_sha256'] or file_hash(source/'case_results.jsonl')!=p['source_results_sha256'] or cfg['profile_id']!=p['source_profile_id']:raise ValueError('OR evidence changed')
    # Recheck all audit records against fixed assignment and artifact/evidence bytes before committing.
    for original,r in zip(current['rows'],p['rows']):
        if original!={k:r.get(k) for k in original} or r['disposition'] not in ('INCLUDED','EXCLUDED_UNSUPPORTED'):raise ValueError('invalid proposal assignment')
        cid=r['case_id'];path=dp.profile_dir(root,p['source_profile_id'])/'fleet_cases'/f'{cid}.json.gz'
        if file_hash(path)!=r['artifact_sha256']:raise ValueError('input changed: '+cid)
        for name in ('result','solution','verification'):
            k=name+'_sha256'
            if k in r and file_hash(source/'cases'/cid/(name+'.json'))!=r[k]:raise ValueError('evidence changed: '+cid)
    if p['summary']!=summarize(p['rows'],rs):raise ValueError('summary changed')
    m=p|{'proposal_sha256':expected_sha,'review':{'reviewer':reviewer.strip(),'rationale':rationale.strip(),'recorded_at':journal.utc()},'splits':{s:[r['case_id'] for r in p['rows'] if r['split']==s and r['disposition']=='INCLUDED'] for s in ('na_train','na_validation','eu_holdout')},'status':'FROZEN_EXPLORATORY','limitations':['Not a blind holdout; EU metadata and OR results exposed.','No near-duplicate or customer-group audit available.','Objective B and NN are not implemented.','Large problems included; future resource limits require a separate declared protocol, not silent exclusion.']}
    m['manifest_sha256_self']=digest(m);dp.atomic(Path(root)/'fleet_selections'/'frozen_dataset.json',m);journal.append(root,'selection_frozen',{'manifest_sha256':m['manifest_sha256_self'],'review':m['review'],'splits':m['splits'],'holdout_status':m['holdout_status']},run_id=sid,key='selection-frozen:'+m['manifest_sha256_self'],origin='human');return m

def recover(root):
    for p in (Path(root)/'fleet_selections').glob('*/status.json'):
        s=dp.read(p)
        if not s.get('done'):
            s.update(phase='interrupted',done=True,error='API restarted; partial audit retained. Start a new selection.');dp.atomic(p,s);journal.append(root,'selection_interrupted',{'processed':s.get('processed',0)},run_id=p.parent.name,key='selection-interrupted:'+p.parent.name)
    m=frozen(root)
    if m:journal.append(root,'selection_frozen',{'manifest_sha256':m['manifest_sha256_self'],'review':m['review'],'splits':m['splits'],'holdout_status':m['holdout_status']},run_id=m['selection_id'],key='selection-frozen:'+m['manifest_sha256_self'],origin='human')


def iter_split(root,split):
    """Future Fleet-v2 consumers: read only the explicitly requested frozen split.
    Streams cases one at a time. No legacy conversion and no automatic holdout access.
    """
    m=frozen(root)
    if not m:raise ValueError('dataset not frozen')
    if split not in m['splits']:raise ValueError('unknown split')
    ids=set(m['splits'][split])
    for row in m['rows']:
        if row['case_id'] not in ids:continue
        if row['split']!=split or row['disposition']!='INCLUDED':raise ValueError('manifest partition mismatch')
        p,h=fe.load_case(root,m['source_profile_id'],row)
        if h!=row['artifact_sha256']:raise ValueError('frozen case hash mismatch')
        yield p
