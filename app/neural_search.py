"""Matched constructive search: identical cached capacity and route replay kernel.
Only vehicle ordering/pruning differs; all actual route moves are checked exactly.
"""
import random,time
from app.local_search import Budget,Exhausted
from app.objective_eval import score
from app.neural_features import Features
import numpy as np
ARMS=('unrestricted','heuristic_topk','neural_topk')

def solve(p,ds,cs,arm,mode,limit,seed=42,topk=8,predict=None):
    if arm not in ARMS or topk<1 or (arm=='neural_topk' and predict is None):raise ValueError('invalid arm')
    b=Budget(mode,limit,safety_seconds=1800);rng=random.Random(seed);vs=p['visits'];fleet=p['fleet'];m=p['travel_seconds'];n=len(vs);K=len(fleet);loc=[v['location'] for v in vs];dur=[v['duration'] for v in vs];ws=[[(w.get('start'),w.get('end')) for w in (v.get('time_windows') or [{}])] for v in vs];flag=p['source_objective']['minimize_vehicles']
    feat=None;rank_cache={};pruned=0;rank_seconds=0.;fallback=0;attempts=0;trace=[];accepted=0
    def make(routes):
        served={i for r in routes for i in r};return {'instance':p['case_id'],'solver':'v0.7.1-'+arm,'routes':[{'vehicle':k,'start_time':fleet[k]['shift_start_time'],'visits':list(r)} for k,r in enumerate(routes) if r],'unserved':[i for i in range(n) if i not in served]}
    def vector(routes,costs):return (n-sum(map(len,routes)),sum(bool(r) for r in routes),sum(costs)) if flag else (n-sum(map(len,routes)),sum(costs))
    best=make([[] for _ in fleet]);key=tuple(score(p,best)['vector']);trace.append({'elapsed_seconds':b.elapsed(),'evaluations':0,'objective_vector':list(key)})
    def evaluate(k,r):
        b.trial();v=fleet[k];t=v['shift_start_time'];prev=v.get('start_location');c=0
        for i in r:
            leg=0 if prev is None else m[prev][loc[i]];c+=leg;t+=leg;start=None
            for a,e in ws[i]:
                q=t if a is None else max(t,a)
                if (e is None or q<=e) and (start is None or q<start):start=q
            if start is None:return None
            t=start+dur[i];prev=loc[i]
        if r and v.get('end_location') is not None:leg=m[prev][v['end_location']];c+=leg;t+=leg
        if r and v.get('shift_end_time') is not None and t>v['shift_end_time']:return None
        return c
    def ranked(i,loads,routes,costs):
        nonlocal feat,rank_seconds
        if arm=='heuristic_topk' and i in rank_cache:return rank_cache[i]
        start=time.perf_counter();feat=feat or Features(p,ds,cs);ks=list(range(K))
        s=feat.heuristic(i,ks) if arm=='heuristic_topk' else predict(*feat.pairs(i,ks,loads,routes,costs))
        if len(s)!=K or not np.isfinite(s).all():raise ValueError('invalid ranking')
        ordered=sorted(ks,key=lambda k:(-float(s[k]),k));rank_cache[i]=ordered;rank_seconds+=time.perf_counter()-start
        return ordered
    def accept(routes,costs):
        nonlocal best,key,accepted
        v=vector(routes,costs)
        if v<key:
            sol=make(routes)
            if tuple(score(p,sol)['vector'])!=v:raise ValueError('incumbent replay mismatch')
            best=sol;key=v;accepted+=1;trace.append({'elapsed_seconds':b.elapsed(),'evaluations':b.count,'objective_vector':list(key)})
    for a in range(8):
        routes=[[] for _ in fleet];loads=[{} for _ in fleet];costs=[0]*K
        try:
            b.check();order=list(range(n));rng.shuffle(order)
            if a%3==0:order.sort(key=lambda i:min((e for _,e in ws[i] if e is not None),default=float('inf')))
            for i in order:
                b.check();eligible=[]
                for k in range(K):
                    b.check()
                    if any(loads[k].get(d,0)+ds[i].get(d,0)>c for d,c in cs[k].items()):pruned+=1
                    else:eligible.append(k)
                if not eligible:continue
                if arm=='unrestricted':first=eligible;rest=[]
                else:
                    es=set(eligible);ordered=[k for k in ranked(i,loads,routes,costs) if k in es];first=ordered[:topk];rest=ordered[topk:]
                # Shared, deterministic positions per (start,visit,vehicle), independent of arm order.
                choice=None
                def search(ks):
                    nonlocal choice
                    for k in ks:
                        r=routes[k];rr=random.Random((seed*1000003+a*10007+i*103+k)&0xffffffff)
                        positions=range(len(r)+1) if len(r)<=24 else sorted({0,len(r),*rr.sample(range(1,len(r)),22)})
                        for pos in positions:
                            c=evaluate(k,r[:pos]+[i]+r[pos:])
                            if c is None:continue
                            kk=(c-costs[k],k,pos)
                            if choice is None or kk<choice[0]:choice=(kk,k,pos,c)
                try:
                    search(first)
                    if choice is None and rest:fallback+=1;search(rest)
                except Exhausted:
                    if choice is not None:
                        _,k,pos,c=choice;routes[k].insert(pos,i);costs[k]=c
                    raise
                if choice is not None:
                    _,k,pos,c=choice;routes[k].insert(pos,i);costs[k]=c
                    for d,q in ds[i].items():loads[k][d]=loads[k].get(d,0)+q
        except Exhausted:pass
        attempts+=1;accept(routes,costs)
        if flag and not b.reason:
            try:
                # Try moving every visit of a used route into other used routes. No partial commits.
                for src in sorted(range(K),key=lambda k:(len(routes[k]),k)):
                    if not routes[src]:continue
                    b.check();rr=[list(r) for r in routes];ll=[dict(x) for x in loads];cc=list(costs)
                    pending=rr[src];rr[src]=[];ll[src]={};cc[src]=0;ok=True
                    for i in pending:
                        choice=None
                        for k in range(K):
                            if k==src or not rr[k] or any(ll[k].get(d,0)+ds[i].get(d,0)>c for d,c in cs[k].items()):continue
                            for pos in range(len(rr[k])+1):
                                c=evaluate(k,rr[k][:pos]+[i]+rr[k][pos:])
                                if c is not None:
                                    candidate=(c-cc[k],k,pos,c)
                                    if choice is None or candidate<choice:choice=candidate
                        if choice is None:ok=False;break
                        _,k,pos,c=choice;rr[k].insert(pos,i);cc[k]=c
                        for d,q in ds[i].items():ll[k][d]=ll[k].get(d,0)+q
                    if ok and vector(rr,cc)<vector(routes,costs):
                        routes,loads,costs=rr,ll,cc;accept(routes,costs)
            except Exhausted:pass
        if b.reason:break
    end=score(p,best);elapsed=b.elapsed()
    if tuple(end['vector'])!=key:raise ValueError('final replay mismatch')
    best.update(runtime_ms=round(elapsed*1000),meta={'arm':arm,'seed':seed,'budget_mode':mode,'budget_limit':limit,'algorithm_seconds':elapsed,'evaluations':b.count,'capacity_pruned_vehicle_candidates':pruned,'ranking_seconds':rank_seconds,'ranked_visits':len(rank_cache),'fallbacks':fallback,'attempts':attempts,'stop_reason':b.reason or 'search_exhausted','objective_vector':list(key),'incumbent_trace':trace,'accepted':accepted,'topk':topk,'evaluation_definition':'one exact time-window/shift route replay after cached capacity pruning; ranking and independent verification timed, not counted'})
    return best
