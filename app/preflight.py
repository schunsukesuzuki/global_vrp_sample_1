"""Independent Gate 0. Necessary conditions only; no NN, OR solver or LLM calls.
Raw reconciliation verifies cached bytes and the supported conversion, not publisher authenticity.
"""
import gzip, hashlib, json, math, re
from decimal import Decimal
from pathlib import Path

GATE_VERSION='0.4.0'

def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def schema_errors(p):
    errors=[]
    def check(ok,msg):
        if not ok: errors.append(msg)
    if not isinstance(p,dict): return ['case must be object']
    check(isinstance(p.get('id'),str) and bool(p.get('id')), 'id required')
    check(p.get('region') in ('NA','EU'),'region must be NA or EU')
    for k in ('capacity','vehicles','horizon'):
        check(type(p.get(k)) is int and p[k]>0,k+' must be positive integer')
    nodes=p.get('nodes'); matrix=p.get('matrix')
    if not isinstance(nodes,list) or not 2<=len(nodes)<=201: return errors+['nodes must have depot and 1..200 customers']
    n=len(nodes); h=p.get('horizon')
    for i,x in enumerate(nodes):
        if not isinstance(x,dict): errors.append(f'node {i}: object required'); continue
        for k,b in [('lon',180),('lat',90)]:
            v=x.get(k); check(type(v) in (int,float) and math.isfinite(v) and -b<=v<=b,f'node {i}: invalid {k}')
        for k in ('demand','early','late','service'):
            v=x.get(k); check(type(v) is int and v>=0,f'node {i}: {k} must be nonnegative integer')
        if type(h) is int:
            for k in ('early','late'):
                if type(x.get(k)) is int: check(x[k]<=h,f'node {i}: {k} outside normalized horizon')
        if i==0: check(all(x.get(k)==0 for k in ('demand','early','service')) and x.get('late')==h,'invalid virtual depot')
    if not isinstance(matrix,list) or len(matrix)!=n: errors.append('matrix row count mismatch')
    else:
        for i,r in enumerate(matrix):
            if not isinstance(r,list) or len(r)!=n: errors.append(f'matrix row {i}: dimension mismatch'); continue
            check(all(type(v) is int and v>=0 for v in r),f'matrix row {i}: nonnegative integer seconds required')
            check(r[i]==0,f'matrix diagonal {i} must be zero')
    if 'endpoints' in p:
        e=p['endpoints']
        check(isinstance(e,dict) and set(e)=={'start','end'},'endpoints contract')
        if isinstance(e,dict):
            for k,v in e.items():
                if v is not None: check(isinstance(v,dict) and all(type(v.get(a)) in (int,float) and math.isfinite(v[a]) and abs(v[a])<=b for a,b in [('lon',180),('lat',90)]),f'endpoint {k}: invalid coordinates')
    return errors

def assignment_bound(m):
    """Exact min-cost assignment relaxation of ONE route. Diagonal prohibited.
    Hungarian algorithm, integer arithmetic; valid also for asymmetric/open virtual depot.
    Subtours allowed, so a lower bound, never a feasibility witness.
    """
    n=len(m); forbidden=(n+1)*(max(map(max,m))+1)
    a=[[forbidden if i==j else v for j,v in enumerate(row)] for i,row in enumerate(m)]
    u=[0]*(n+1); v=[0]*(n+1); p=[0]*(n+1); way=[0]*(n+1)
    for i in range(1,n+1):
        p[0]=i; j0=0; minv=[math.inf]*(n+1); used=[False]*(n+1)
        while True:
            used[j0]=True; i0=p[j0]; delta=math.inf; j1=0
            for j in range(1,n+1):
                if not used[j]:
                    cur=a[i0-1][j-1]-u[i0]-v[j]
                    if cur<minv[j]: minv[j]=cur; way[j]=j0
                    if minv[j]<delta: delta=minv[j]; j1=j
            for j in range(n+1):
                if used[j]: u[p[j]]+=delta; v[j]-=delta
                else: minv[j]-=delta
            j0=j1
            if p[j0]==0: break
        while j0:
            j1=way[j0]; p[j0]=p[j1]; j0=j1
    return sum(a[p[j]-1][j-1] for j in range(1,n+1))

def shortest(m,reverse=False):
    n=len(m); d=[math.inf]*n; d[0]=0; done=set()
    for _ in range(n):
        i=min((j for j in range(n) if j not in done),key=d.__getitem__); done.add(i)
        for j in range(n):
            if j not in done: d[j]=min(d[j],d[i]+(m[j][i] if reverse else m[i][j]))
    return d

def feasibility(p):
    m=p['matrix']; xs=p['nodes'][1:]; n=len(m); q=p['capacity']; k=p['vehicles']; h=p['horizon']
    demand=sum(x['demand'] for x in xs); service=sum(x['service'] for x in xs)
    bounds={'demand':demand,'fleet_capacity':q*k,'capacity_min_vehicles':(demand+q-1)//q,'service_seconds':service,'fleet_shift_seconds':k*h}
    proofs=[]
    def prove(code,**data): proofs.append({'code':code,**data})
    if demand>q*k: prove('TOTAL_CAPACITY',required=demand,available=q*k)
    for i,x in enumerate(xs,1):
        if x['demand']>q: prove('SINGLE_CUSTOMER_CAPACITY',customer=i,required=x['demand'],available=q)
    # Every customer needs an entering and a leaving edge; count either set, not both.
    incoming=sum(min(m[j][i] for j in range(n) if j!=i) for i in range(1,n))
    outgoing=sum(min(m[i][j] for j in range(n) if j!=i) for i in range(1,n))
    travel=max(incoming,outgoing)
    bounds.update(incoming_arc_lower_bound=incoming,outgoing_arc_lower_bound=outgoing)
    if k==1:
        a=assignment_bound(m); bounds['assignment_travel_lower_bound']=a; travel=max(travel,a)
    bounds.update(travel_lower_bound=travel,total_work_lower_bound=travel+service)
    if travel+service>k*h: prove('FLEET_TIME_LOWER_BOUND',required=travel+service,available=k*h)
    # Use shortest-path relaxation, not direct depot arcs: OSRM matrix may be nonmetric.
    f,b=shortest(m),shortest(m,True)
    for i,x in enumerate(xs,1):
        earliest=max(f[i],x['early'])
        if earliest>x['late']: prove('CUSTOMER_TIME_WINDOW',customer=i,earliest_lower_bound=earliest,latest=x['late'])
        if earliest+x['service']+b[i]>h: prove('CUSTOMER_SHIFT_LOWER_BOUND',customer=i,required=earliest+x['service']+b[i],available=h)
    return {'status':'PROVEN_INFEASIBLE' if proofs else 'FEASIBILITY_UNKNOWN','proofs':proofs,'bounds':bounds}

def raw_audit(p,raw_dir):
    """Replay the published supported mapping against locally cached original gzip.
    This is a converter replay + hash audit, not an independent implementation of every source rule.
    """
    from scripts.import_routific import convert,region_of,TYPES,REPO
    prov=p.get('provenance'); prov=prov if isinstance(prov,dict) else {}; digest=prov.get('raw_sha256',''); revision=prov.get('revision','')
    if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest) or not isinstance(revision,str) or not re.fullmatch('[0-9a-f]{40}',revision):
        return {'status':'SOURCE_UNVERIFIED','reason':'missing/invalid pinned source hash or revision'}
    path=Path(raw_dir)/f'{digest}.json.gz'
    if not path.is_file(): return {'status':'SOURCE_UNVERIFIED','reason':'raw gzip missing; re-import with v0.4 importer','raw_sha256':digest}
    try:
        blob=path.read_bytes()
        if hashlib.sha256(blob).hexdigest()!=digest: return {'status':'SEMANTIC_MISMATCH','reason':'raw gzip SHA256 mismatch'}
        raw=json.loads(gzip.decompress(blob)); typ=raw.get('type')
        if typ not in TYPES or not re.fullmatch(r'pb-\d+',str(raw.get('name'))): raise ValueError('unexpected source identity')
        expected=f'{REPO}/blob/{revision}/datasets/public-benchmark/{typ}/{raw["name"]}.json.gz'
        if prov.get('source_url')!=expected: raise ValueError('source URL/revision/identity mismatch')
        # Fail closed on unfamiliar fields, which could encode constraints not modeled here.
        allowed=[(raw,{'name','type','locations','vehicles','visits','distances','minimize_vehicles'})]
        allowed += [(x,{'lat','lng'}) for x in raw['locations']]
        allowed += [(x,{'id','start_location','end_location','shift_start_time','shift_end_time','capacity'}) for x in raw['vehicles']]
        allowed += [(x,{'id','location','duration','time_windows','demand','precedence'}) for x in raw['visits']]
        allowed += [(w,{'start','end'}) for x in raw['visits'] for w in (x.get('time_windows') or [])]
        unknown=sorted({str(k) for x,keys in allowed for k in set(x)-keys})
        if unknown: raise ValueError('unsupported source fields: '+', '.join(unknown))
        if type(raw.get('minimize_vehicles')) is not bool: raise ValueError('source objective flag missing/invalid')
        # Independent field mapping checks (without calling the converter): catch wrong
        # vehicle count, visit indexing, arc direction, capacity scaling and shift origin.
        vs=raw['vehicles']; visits=raw['visits']; v=vs[0]; m=raw['distances']; indices=[x['location'] for x in visits]
        start=v.get('start_location'); end=v.get('end_location'); base=v['shift_start_time']; shift_end=v.get('shift_end_time')
        checks=[]
        if p['vehicles']!=len(vs): checks.append('vehicles')
        if len(p['nodes'])!=len(visits)+1: checks.append('visit_count')
        else:
            for i,visit in enumerate(visits,1):
                loc=raw['locations'][indices[i-1]]; node=p['nodes'][i]
                if (node['lon'],node['lat'],node['service'])!=(loc['lng'],loc['lat'],visit['duration']): checks.append(f'visit[{i}].location/service')
                if p['matrix'][0][i]!=(m[start][indices[i-1]] if start is not None else 0) or p['matrix'][i][0]!=(m[indices[i-1]][end] if end is not None else 0): checks.append(f'visit[{i}].depot_arcs')
                if any(p['matrix'][i][j]!=m[indices[i-1]][idx] for j,idx in enumerate(indices,1)): checks.append(f'visit[{i}].matrix')
                tw=(visit.get('time_windows') or [{}])[0]; early=tw.get('start'); late=tw.get('end')
                if node['early']!=(max(0,early-base) if early is not None else 0) or node['late']!=(min(p['horizon'],late-base) if late is not None else p['horizon']): checks.append(f'visit[{i}].time_window')
                cap=v.get('capacity'); d=visit.get('demand')
                if cap is None or cap=={}:
                    if node['demand']!=0: checks.append(f'visit[{i}].neutral_demand')
                else:
                    if isinstance(cap,dict):
                        key,c=next(iter(cap.items())); d=d.get(key,0) if isinstance(d,dict) else d; cap=c
                    # Ratio equality ensures the integer scaling is lossless for capacity constraints.
                    if Decimal(node['demand'])*Decimal(str(cap))!=Decimal(p['capacity'])*Decimal(str(d or 0)): checks.append(f'visit[{i}].demand/capacity')
        if shift_end is not None and p['horizon']!=shift_end-base: checks.append('horizon')
        if p.get('original_minimize_vehicles') is not raw['minimize_vehicles']: checks.append('objective_flag')
        if checks: return {'status':'SEMANTIC_MISMATCH','reason':'independent raw field mapping mismatch','fields':checks}
        reconstructed=convert(raw,region_of(raw))
        keys=('id','region','nodes','matrix','capacity','vehicles','horizon','endpoints','original_minimize_vehicles','data_kind','public','source')
        mismatch=[k for k in keys if p.get(k)!=reconstructed.get(k)]
        for k,value in reconstructed['provenance'].items():
            if prov.get(k)!=value: mismatch.append('provenance.'+k)
        if mismatch: return {'status':'SEMANTIC_MISMATCH','reason':'raw-to-normalized mismatch','fields':mismatch}
        return {'status':'SOURCE_REPLAY_PASS','raw_sha256':digest,'revision':revision,'checked_fields':list(keys),'method':'cached source hash + independent core field mapping + supported converter replay; no network authentication'}
    except Exception as e: return {'status':'SEMANTIC_MISMATCH','reason':str(e) or type(e).__name__}

def audit_case(p,split,raw_dir,ack_travel_only=False,*,source_check=True):
    r={'case_id':p.get('id','<unknown>') if isinstance(p,dict) else '<unknown>','split':split,'schema_errors':schema_errors(p),'blockers':[],'warnings':[]}
    if r['schema_errors']:
        return r|{'status':'SCHEMA_INVALID','blockers':['SCHEMA_INVALID'],'allow_optimization':False}
    try: r['normalized_sha256']=canonical_hash(p)
    except (ValueError,TypeError): return r|{'status':'SCHEMA_INVALID','blockers':['SCHEMA_INVALID'],'schema_errors':['non-JSON/nonfinite value'],'allow_optimization':False}
    r['feasibility']=feasibility(p)
    r['source']=raw_audit(p,raw_dir) if source_check else {'status':'NOT_CHECKED','reason':'diagnostic only'}
    flag=p.get('original_minimize_vehicles'); r['objective']={'source_minimize_vehicles':flag,'app_objective':'all visits required; minimize total travel seconds only','acknowledged_travel_only':ack_travel_only,'source_allows_unserved':True}
    if flag is True:
        r['warnings'].append('Source prefers fewer vehicles; app does not. This is a restricted travel-only experiment, not reproduction of the source objective.')
        if not ack_travel_only: r['blockers'].append('OBJECTIVE_MISMATCH')
    elif flag is not False: r['blockers'].append('OBJECTIVE_UNVERIFIED')
    if r['source']['status']!='SOURCE_REPLAY_PASS': r['blockers'].append(r['source']['status'])
    if r['feasibility']['proofs']: r['blockers'].append('PROVEN_INFEASIBLE')
    r['status']=next((s for s in ('PROVEN_INFEASIBLE','SEMANTIC_MISMATCH','SOURCE_UNVERIFIED','OBJECTIVE_MISMATCH','OBJECTIVE_UNVERIFIED','NOT_CHECKED') if s in r['blockers']),'FEASIBILITY_UNKNOWN')
    r['allow_optimization']=not r['blockers']; return r

def audit_dataset(dataset,raw_dir,ack_travel_only=False,on_case=None):
    cases=[]; issues=[]; ids=set(); hashes=set()
    splits=dataset.get('splits') if isinstance(dataset,dict) else None
    if not isinstance(splits,dict): splits={}; issues.append('splits missing/invalid')
    if set(splits)!={'train','validation','holdout'}: issues.append('expected exactly train/validation/holdout')
    if not isinstance(dataset,dict): dataset={}
    if dataset.get('schema_version')!=1: issues.append('unsupported dataset schema')
    for split,region in [('train','NA'),('validation','NA'),('holdout','EU')]:
        ps=splits.get(split)
        if not isinstance(ps,list) or not ps: issues.append('missing/empty '+split); continue
        for p in ps:
            r=audit_case(p,split,raw_dir,ack_travel_only)
            if isinstance(p,dict):
                prov=p.get('provenance'); prov=prov if isinstance(prov,dict) else {}; digest=prov.get('raw_sha256'); cid=p.get('id')
                if p.get('region')!=region or p.get('data_kind')!='real_customer_derived' or prov.get('revision')!=dataset.get('revision'):
                    r['blockers'].append('SEMANTIC_MISMATCH'); r['warnings'].append('split region/data kind/revision mismatch')
                if (isinstance(cid,str) and cid in ids) or (isinstance(digest,str) and digest in hashes): r['blockers'].append('DATA_LEAKAGE'); r['warnings'].append('duplicate case id or raw hash across dataset')
                if isinstance(cid,str): ids.add(cid)
                if isinstance(digest,str): hashes.add(digest)
            r['allow_optimization']=not r['blockers']
            if r['status']=='FEASIBILITY_UNKNOWN' and r['blockers']: r['status']=r['blockers'][0]
            cases.append(r)
            if on_case: on_case(r)
    profile={}
    for split in ('train','validation','holdout'):
        ps=splits.get(split); ps=ps if isinstance(ps,list) else []
        valid=[p for p in ps if not schema_errors(p)]
        profile[split]={'schema_valid_cases':len(valid),'positive_demand_cases':sum(any(n['demand']>0 for n in p['nodes'][1:]) for p in valid),'multi_vehicle_cases':sum(p['vehicles']>1 for p in valid),'source_types':sorted({str((p.get('provenance') if isinstance(p.get('provenance'),dict) else {}).get('original_type')) for p in valid})}
    warnings=[]
    if profile['train']['positive_demand_cases']==0: warnings.append('No positive-demand training cases; capacity-aware generalization cannot be established. Dataset selection redesign deferred.')
    if profile['train']['multi_vehicle_cases']==0: warnings.append('No multi-vehicle training cases; fleet assignment generalization cannot be established.')
    return {'dataset_profile':profile,'dataset_warnings':warnings,'gate_version':GATE_VERSION,'status':'PASS_NECESSARY_CHECKS' if not issues and cases and all(x['allow_optimization'] for x in cases) else 'BLOCKED','dataset_issues':issues,'cases':cases,'acknowledged_travel_only':ack_travel_only,'note':'Passing necessary conditions is not proof of feasibility. All splits blocked if any case fails; no silent exclusions or constraint changes.'}
