"""Budgeted heterogeneous route search. Objective B remains independently replayed.
A trial is one full route feasibility/cost evaluation (including failed attempts).
Route-elimination and swaps consume one trial per route checked, not per move.
"""
import random,time,math
from app.fleet_or import supported
from app.objective_eval import score

ALGORITHM='fleet-v2-incumbent-local-search-v1'
REFERENCE='fleet-v2-counted-insertion-v1'

class Exhausted(Exception): pass

class Budget:
    def __init__(self, mode, limit, safety_seconds=180):
        if mode not in ('evaluations','wall') or not math.isfinite(limit) or limit<=0 or (mode=='evaluations' and int(limit)!=limit):raise ValueError('invalid budget')
        self.mode=mode;self.limit=limit;self.start=time.perf_counter();self.count=0;self.safety=safety_seconds;self.reason=None
    def elapsed(self):return time.perf_counter()-self.start
    def check(self):
        if self.mode=='evaluations' and self.count>=self.limit:self.reason='evaluation_limit'
        elif self.elapsed()>=(self.limit if self.mode=='wall' else self.safety):self.reason='wall_limit' if self.mode=='wall' else 'safety_timeout'
        if self.reason:raise Exhausted
    def trial(self):self.check();self.count+=1
    def fraction(self):return self.count/self.limit if self.mode=='evaluations' else self.elapsed()/self.limit


def solve(p,mode,limit,seed=42,local=True,safety_seconds=180):
    b=Budget(mode,limit,safety_seconds);ds,cs=supported(p)
    visits=p['visits'];fleet=p['fleet'];m=p['travel_seconds'];n=len(visits);K=len(fleet)
    loc=[v['location'] for v in visits];duration=[v['duration'] for v in visits]
    windows=[[(w.get('start'),w.get('end')) for w in (v.get('time_windows') or [{}])] for v in visits]
    flag=p['source_objective']['minimize_vehicles'];rng=random.Random(seed);lr=random.Random(seed+104729)
    trace=[];moves={k:0 for k in ('construction','reinsert','relocate','swap','route_elimination','two_opt')};attempts=0
    def solution(routes):
        served={i for r in routes for i in r}
        return {'instance':p['case_id'],'solver':ALGORITHM if local else REFERENCE,'routes':[{'vehicle':k,'start_time':fleet[k]['shift_start_time'],'visits':list(r)} for k,r in enumerate(routes) if r],'unserved':[i for i in range(n) if i not in served]}
    def obj(routes,cost):
        u=n-sum(map(len,routes));return (u,sum(bool(r) for r in routes),sum(cost)) if flag else (u,sum(cost))
    def evaluate(k,r):
        b.trial();v=fleet[k];load={};t=v['shift_start_time'];prev=v.get('start_location');travel=0
        for i in r:
            for dim,q in ds[i].items():load[dim]=load.get(dim,0)+q
            if any(load.get(dim,0)>cap for dim,cap in cs[k].items()):return None
            leg=0 if prev is None else m[prev][loc[i]];travel+=leg;t+=leg
            starts=[t if a is None else max(t,a) for a,e in windows[i] if e is None or (t if a is None else max(t,a))<=e]
            if not starts:return None
            t=min(starts)+duration[i];prev=loc[i]
        if r and v.get('end_location') is not None:
            leg=m[prev][v['end_location']];travel+=leg;t+=leg
        if r and v.get('shift_end_time') is not None and t>v['shift_end_time']:return None
        return travel
    best=[[] for _ in fleet];bc=[0]*K;key=obj(best,bc)
    def record(stage):trace.append({'stage':stage,'evaluations':b.count,'elapsed_seconds':b.elapsed(),'objective_vector':list(key)})
    record('empty')
    def accept(routes,cost,stage):
        nonlocal best,bc,key
        k=obj(routes,cost)
        if k>=key:return False
        # Independent verifier before committing every incumbent.
        if tuple(score(p,solution(routes))['vector'])!=k:raise ValueError('incumbent replay mismatch')
        best=[list(r) for r in routes];bc=list(cost);key=k;moves[stage]+=1;record(stage);return True
    def positions(r,randomizer):
        return range(len(r)+1) if len(r)<=24 else sorted({0,len(r),*randomizer.sample(range(1,len(r)),min(22,len(r)-1))})
    def insert(routes,cost,i,ks,randomizer):
        choice=None
        for k in ks:
            b.check()
            for pos in positions(routes[k],randomizer):
                r=routes[k][:pos]+[i]+routes[k][pos:];c=evaluate(k,r)
                if c is None:continue
                kk=(c-cost[k],k,pos)
                if choice is None or kk<choice[0]:choice=(kk,k,r,c)
        return choice
    def put(routes,cost,choice):
        _,k,r,c=choice;routes[k]=r;cost[k]=c
    due=lambda i:min((e for a,e in windows[i] if e is not None),default=float('inf'))
    def construct(attempt):
        order=list(range(n));rng.shuffle(order)
        if attempt%3==0:order.sort(key=due)
        routes=[[] for _ in fleet];cost=[0]*K
        try:
            for i in order:
                b.check()
                if local and b.fraction()>=.5:break
                choice=insert(routes,cost,i,range(K),rng)
                if choice:put(routes,cost,choice)
        except Exhausted:pass
        accept(routes,cost,'construction')
    def changes(patches,stage):
        routes=list(best);cost=list(bc)
        for k,r in patches.items():
            c=evaluate(k,r)
            if c is None:return False
            routes[k]=r;cost[k]=c
        return accept(routes,cost,stage)
    def local_pass():
        # Unserved insertion first; then optional vehicle elimination, then relocate/swap/reversal.
        assigned={i for r in best for i in r};missing=list(set(range(n))-assigned);lr.shuffle(missing)
        for i in missing:
            b.check();routes=list(best);cost=list(bc);choice=insert(routes,cost,i,range(K),lr)
            if choice:
                put(routes,cost,choice)
                if accept(routes,cost,'reinsert'):return True
        active=[k for k,r in enumerate(best) if r]
        if flag and len(active)>1:
            for k in sorted(active,key=lambda k:(len(best[k]),k)):
                b.check();routes=list(best);cost=list(bc);old=routes[k];routes[k]=[];cost[k]=0
                for i in old:
                    choice=insert(routes,cost,i,[j for j in active if j!=k],lr)
                    if choice is None:break
                    put(routes,cost,choice)
                else:
                    if accept(routes,cost,'route_elimination'):return True
        # Bound neighborhoods using randomized ordering; budget is checked per route trial.
        source=[(k,i) for k in active for i in range(len(best[k]))];lr.shuffle(source)
        for k,i in source:
            b.check();r=best[k];x=r[i];targets=list(range(K));lr.shuffle(targets)
            for j in targets:
                if k==j:continue
                for pos in positions(best[j],lr):
                    if changes({k:r[:i]+r[i+1:],j:best[j][:pos]+[x]+best[j][pos:]},'relocate'):return True
            # intra-route reversal incl. asymmetric matrix
            ends=list(range(i+2,len(r)+1));lr.shuffle(ends)
            for end in ends[:24]:
                if changes({k:r[:i]+list(reversed(r[i:end]))+r[end:]},'two_opt'):return True
            for j in targets:
                if j==k:continue
                ix=list(range(len(best[j])));lr.shuffle(ix)
                for h in ix[:24]:
                    q=best[j]
                    if changes({k:r[:i]+[q[h]]+r[i+1:],j:q[:h]+[x]+q[h+1:]},'swap'):return True
        return False
    initial=None
    try:
        for a in range(8):
            b.check()
            if local and a>=1 and b.fraction()>=.5:break
            construct(a);attempts+=1
        initial=list(key);record('initial_frozen')
        if local:
            while True:
                b.check()
                if not local_pass():break
    except Exhausted:pass
    if initial is None:initial=list(key);record('initial_frozen')
    out=solution(best);final=score(p,out)
    if tuple(final['vector'])!=key or key>tuple(initial):raise ValueError('incumbent preservation failed')
    elapsed=b.elapsed();out.update(runtime_ms=round(elapsed*1000),meta={'seed':seed,'budget_mode':mode,'budget_limit':limit,'algorithm_seconds':elapsed,'evaluations':b.count,'attempts':attempts,'stop_reason':b.reason or 'search_exhausted','initial_objective':initial,'objective_vector':list(key),'incumbent_trace':trace,'accepted_moves':moves,'evaluation_definition':'one route replay, including capacity rejected; independent incumbent/final verification not counted but timed','safety_seconds':safety_seconds})
    return out
