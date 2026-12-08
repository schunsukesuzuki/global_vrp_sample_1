"""Verified ex-post algorithm portfolio, not a learned ex-ante selector.
Each arm starts independently; no hidden warm starts or budget transfers.
"""
import time
from collections import Counter
from app import dataset_profile as dp, fleet_or, objective_eval as ev, neural_search as ns

ARMS=('unrestricted','heuristic_topk','imitation_topk','neural_topk')
PROTOCOL='verified-portfolio-v1'

def allocation(cap):
    if int(cap)!=cap or cap<len(ARMS):raise ValueError('invalid portfolio evaluation cap')
    q,r=divmod(int(cap),len(ARMS))
    return {a:q+(i<r) for i,a in enumerate(ARMS)}

def outcome(a,b):
    return 'IMPROVED' if tuple(b)<tuple(a) else 'REGRESSED' if tuple(b)>tuple(a) else 'TIED'

def recommend(p, case, arms, caps, dest, *, allow_subset=False):
    """Replay every candidate; fail closed on missing/invalid candidate. Exact ties use fixed order."""
    active=tuple(a for a in ARMS if caps.get(a,0)>0)
    if set(caps)!=set(ARMS) or any(type(v) is not int or v<0 for v in caps.values()) or not active or set(arms)!=set(active) or (not allow_subset and active!=ARMS):raise ValueError('incomplete portfolio')
    t=time.perf_counter(); candidates={}
    for a in active:
        sol=dp.read(case/(a+'_solution.json')); sc=ev.score(p,sol); saved=dp.read(case/(a+'_verification.json'))
        if sc!=saved or sc['vector']!=arms[a]['objective_vector']:raise ValueError('portfolio evidence mismatch: '+a)
        meta=sol['meta']; count=meta['evaluations']
        if meta['stop_reason']!=arms[a]['stop_reason'] or meta['algorithm_seconds']!=arms[a]['algorithm_seconds']:raise ValueError('portfolio metadata mismatch: '+a)
        if meta['budget_mode']!='evaluations' or meta['budget_limit']!=caps[a] or count!=arms[a]['evaluations'] or not 0<=count<=caps[a]:raise ValueError('portfolio budget mismatch: '+a)
        candidates[a]=(sol,sc)
    order=sorted(active,key=lambda a:(tuple(candidates[a][1]['vector']),ARMS.index(a)))
    best=order[0];runner=order[1] if len(order)>1 else None;sol,sc=candidates[best]; other=candidates[runner][1] if runner else None
    decisive=next(({'metric':k,'winner':x,'runner_up':y,'reduction':y-x} for k,x,y in zip(sc['priority'],sc['vector'],other['vector'] if other else []) if x!=y),None)
    dest.mkdir(parents=True,exist_ok=True);dp.atomic(dest/'recommended_solution.json',sol);dp.atomic(dest/'recommended_verification.json',sc)
    status='PROVISIONAL' if any(arms[a]['stop_reason']=='safety_timeout' for a in active) else 'VERIFIED'
    record={'status':status,'selected_arm':best,'objective_priority':sc['priority'],'objective_vector':sc['vector'],'served_count':sc['verification']['served_count'],'unserved_count':sc['verification']['unserved_count'],'used_vehicle_count':sc['verification']['used_vehicle_count'],'total_travel_seconds':sc['verification']['total_travel_seconds'],'all_served':sc['verification']['all_served'],'runner_up':runner,'decisive_metric':decisive,'tied_arms':[a for a in order if candidates[a][1]['vector']==sc['vector']],'ranked_alternatives':[{'arm':a,'objective_vector':candidates[a][1]['vector'],'evaluations':arms[a]['evaluations'],'algorithm_seconds':arms[a]['algorithm_seconds'],'stop_reason':arms[a]['stop_reason']} for a in order],'allocated_evaluations':caps,'total_cap':sum(caps.values()),'evaluations':sum(arms[a]['evaluations'] for a in active),'algorithm_seconds':sum(arms[a]['algorithm_seconds'] for a in active),'selection_seconds':time.perf_counter()-t,'tie_break':'fixed arm order; no claim of superiority on ties','recommendation_type':'best independently verified observed solution; not an ex-ante prediction'}
    dp.atomic(dest/'recommendation.json',record);return record

def shared_search(p,case,cap,seed,topk,predict,imitation,offset,verify_trace,proof=None):
    return allocated_search(p,case,allocation(cap),seed,topk,predict,imitation,offset,verify_trace,proof)

def allocated_search(p,case,caps,seed,topk,predict,imitation,offset,verify_trace,proof=None):
    if set(caps)!=set(ARMS) or any(type(v) is not int or v<0 for v in caps.values()) or not any(caps.values()):raise ValueError('invalid allocation')
    ds,cs=fleet_or.supported(p);out={};case.mkdir(parents=True,exist_ok=True)
    order=ARMS[offset%4:]+ARMS[:offset%4]
    for name in order:
        if caps[name]==0:continue
        arm='neural_topk' if name=='imitation_topk' else name
        sol=ns.solve(p,ds,cs,arm,'evaluations',caps[name],seed,topk,imitation if name=='imitation_topk' else predict if name=='neural_topk' else None)
        if name=='imitation_topk':sol['meta']['arm']=name;sol['solver']+='-imitation'
        sc=ev.score(p,sol);verify_trace(sol,sc);v=sc['verification'];meta=sol['meta']
        if proof=='PROVEN_INFEASIBLE' and v['all_served']:raise ValueError('proof contradiction')
        dp.atomic(case/(name+'_solution.json'),sol);dp.atomic(case/(name+'_verification.json'),sc)
        out[name]={k:v[k] for k in ('served_count','unserved_count','used_vehicle_count','total_travel_seconds','all_served')}|{'objective_vector':sc['vector'],'algorithm_seconds':meta['algorithm_seconds'],'evaluations':meta['evaluations'],'stop_reason':meta['stop_reason']}
    return out,recommend(p,case,out,caps,case,allow_subset=True)

def summarize(results):
    valid=[r for r in results if r['status']=='VERIFIED' and r.get('portfolio_shared',{}).get('status')=='VERIFIED' and r.get('portfolio_full',{}).get('status')=='VERIFIED']
    out={'gate_pass':bool(results) and len(valid)==len(results),'verified_cases':len(valid),'note':'Shared: total replay cap equals one standalone arm cap, not equal actual work or time. Full: four standalone caps; reuses their solutions. No ex-ante selection or EU evaluation.'}
    for key in ('portfolio_shared','portfolio_full'):
        ps=[r[key] for r in valid];out[key]={'cases':len(ps),'served':sum(x['served_count'] for x in ps),'unserved':sum(x['unserved_count'] for x in ps),'all_served_cases':sum(x['all_served'] for x in ps),'total_travel_seconds':sum(x['total_travel_seconds'] for x in ps),'evaluations':sum(x['evaluations'] for x in ps),'total_cap':sum(x['total_cap'] for x in ps),'algorithm_seconds':sum(x['algorithm_seconds'] for x in ps),'selection_seconds':sum(x['selection_seconds'] for x in ps),'selected_arms':dict(Counter(x['selected_arm'] for x in ps)),'tied_cases':sum(len(x['tied_arms'])>1 for x in ps),'vs_standalone':{a:dict(Counter(outcome(r['arms'][a]['objective_vector'],r[key]['objective_vector']) for r in valid)) for a in ARMS}}
    return out
