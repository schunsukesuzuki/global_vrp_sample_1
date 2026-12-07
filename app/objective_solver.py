"""Objective-aware constructive heuristic, same search envelope as v0.4.3.
No claim of global optimality. Independently scored in objective_eval.
"""
import random,time
from app.fleet_or import supported

ALGORITHM='fleet-v2-objective-b-insertion-v1'

def solve(p, seconds, seed=42):
    ds,cs=supported(p); return construct(p,seconds,seed,ds,cs)

def construct(p,seconds,seed,ds,cs):
    begin=time.perf_counter(); deadline=begin+seconds; rng=random.Random(seed)
    vs=p['visits']; fleet=p['fleet']; m=p['travel_seconds']; n=len(vs); K=len(fleet)
    loc=[v['location'] for v in vs]; service=[v['duration'] for v in vs]
    windows=[[(w.get('start'),w.get('end')) for w in (v.get('time_windows') or [{}])] for v in vs]
    def evaluate(k,route):
        v=fleet[k]; t=v['shift_start_time']; prev=v.get('start_location'); travel=0
        for i in route:
            leg=0 if prev is None else m[prev][loc[i]];travel+=leg;t+=leg
            best=None
            for a,b in windows[i]:
                s=t if a is None else max(t,a)
                if (b is None or s<=b) and (best is None or s<best):best=s
            if best is None:return None
            t=best+service[i];prev=loc[i]
        if route and v.get('end_location') is not None:
            leg=m[prev][v['end_location']];travel+=leg;t+=leg
        if v.get('shift_end_time') is not None and t>v['shift_end_time']:return None
        return travel
    def make(routes):
        assigned={i for r in routes for i in r}
        return {'instance':p['case_id'],'solver':ALGORITHM,'routes':[{'vehicle':k,'start_time':fleet[k]['shift_start_time'],'visits':r} for k,r in enumerate(routes) if r],'unserved':[i for i in range(n) if i not in assigned]}
    # Exact lexicographic comparisons; never a weighted penalty.
    flag=p['source_objective']['minimize_vehicles']
    def objective(unserved,used,travel):
        return (unserved,used,travel) if flag else (unserved,travel)
    best=make([[] for _ in fleet]); best_key=objective(n,0,0); attempts=0; tested=0; checkpoints=[]
    due=lambda i:min((b for a,b in windows[i] if b is not None),default=float('inf'))
    for attempt in range(8):
        if time.perf_counter()>=deadline:break
        order=list(range(n));rng.shuffle(order)
        if attempt%3==0:order.sort(key=due)
        routes=[[] for _ in fleet]; loads=[{} for _ in fleet]; costs=[0]*K; served=0
        for i in order:
            if time.perf_counter()>=deadline:break
            choice=None
            for k in range(K):
                if time.perf_counter()>=deadline:break
                if any(loads[k].get(d,0)+ds[i].get(d,0)>c for d,c in cs[k].items()):continue
                r=routes[k]
                # Full insertion for short routes, bounded deterministic sample for longer ones.
                positions=range(len(r)+1) if len(r)<=24 else sorted({0,len(r),*rng.sample(range(1,len(r)),min(22,len(r)-1))})
                for pos in positions:
                    if time.perf_counter()>=deadline:break
                    candidate=r[:pos]+[i]+r[pos:]; cost=evaluate(k,candidate);tested+=1
                    if cost is None:continue
                    key=((int(not r),cost-costs[k],k,pos) if flag else (cost-costs[k],k,pos))
                    if choice is None or key<choice[0]:choice=(key,k,candidate,cost)
            if choice is not None:
                _,k,r,cost=choice;routes[k]=r;costs[k]=cost;served+=1
                for d,q in ds[i].items():loads[k][d]=loads[k].get(d,0)+q
        attempts+=1; used=sum(bool(r) for r in routes); travel=sum(costs); key=objective(n-served,used,travel)
        if key<best_key:
            best_key=key;best=make(routes);checkpoints.append({'elapsed_seconds':time.perf_counter()-begin,'unserved_count':n-served,'used_vehicle_count':used,'travel_seconds':travel,'objective_vector':list(key)})
        if time.perf_counter()>=deadline:break
    elapsed=time.perf_counter()-begin
    best.update(runtime_ms=round(elapsed*1000),meta={'seed':seed,'budget_seconds':seconds,'algorithm_seconds':elapsed,'attempts':attempts,'insertion_trials':tested,'time_limit_reached':elapsed>=seconds,'incumbent_trace':checkpoints,'objective':'Objective B: coverage then optional vehicle count then travel; bounded heuristic','minimize_vehicles_source':p['source_objective']['minimize_vehicles']})
    return best
