"""Bounded counterfactual labels on constructive states; no learned reward or RL.
Each candidate is forced at the SAME state, then the SAME next visits are
processed by a fixed classical continuation. All endpoints independently replayed.
"""
import random,time
from dataclasses import dataclass
from itertools import combinations
from app import neural_features as nf, objective_eval as ev, fleet_schema
from app.local_search import Budget, Exhausted

PROTOCOL='fleet-counterfactual-rollout-v1'
STATES=12
HORIZON=16
CANDIDATES=4
CONTINUATION_TOPK=4
CASE_CAP=300_000
SAFETY_SECONDS=1800

@dataclass
class State:
    routes:list
    loads:list
    costs:list
    def clone(self):return State([list(r) for r in self.routes],[dict(l) for l in self.loads],list(self.costs))

class Kernel:
    def __init__(self,p,ds,cs,budget,seed):
        self.p=p;self.ds=ds;self.cs=cs;self.b=budget;self.seed=seed
        self.f=nf.Features(p,ds,cs);self.n=self.f.n;self.K=self.f.K;self.ranks={}
    def empty(self):return State([[] for _ in range(self.K)],[{} for _ in range(self.K)],[0]*self.K)
    def eligible(self,s,i):
        return [k for k in range(self.K) if all(s.loads[k].get(d,0)+self.ds[i].get(d,0)<=c for d,c in self.cs[k].items())]
    def ranked(self,s,i):
        if i not in self.ranks:
            h=self.f.heuristic(i,list(range(self.K)));self.ranks[i]=sorted(range(self.K),key=lambda k:(-float(h[k]),k))
        ok=set(self.eligible(s,i));return [k for k in self.ranks[i] if k in ok]
    def evaluate(self,k,r):
        self.b.trial();v=self.f.k[k];m=self.f.m;t=v['shift_start_time'];prev=v.get('start_location');cost=0
        for i in r:
            x=self.f.v[i];loc=x['location'];leg=0 if prev is None else m[prev][loc];cost+=leg;t+=leg
            windows=x.get('time_windows') or [{}];starts=[]
            for w in windows:
                a,e=w.get('start'),w.get('end');q=t if a is None else max(t,a)
                if e is None or q<=e:starts.append(q)
            if not starts:return None
            t=min(starts)+x['duration'];prev=loc
        if r and v.get('end_location') is not None:
            leg=m[prev][v['end_location']];cost+=leg;t+=leg
        if r and v.get('shift_end_time') is not None and t>v['shift_end_time']:return None
        return cost
    def best(self,s,i,ks):
        choice=None
        for k in ks:
            r=s.routes[k];rr=random.Random((self.seed*1000003+i*103+k)&0xffffffff)
            positions=range(len(r)+1) if len(r)<=24 else sorted({0,len(r),*rr.sample(range(1,len(r)),22)})
            for pos in positions:
                c=self.evaluate(k,r[:pos]+[i]+r[pos:])
                if c is not None:
                    a=(c-s.costs[k],k,pos,c)
                    if choice is None or a<choice:choice=a
        return choice
    def apply(self,s,i,choice):
        if choice is None:return
        _,k,pos,c=choice;s.routes[k].insert(pos,i);s.costs[k]=c
        for d,q in self.ds[i].items():s.loads[k][d]=s.loads[k].get(d,0)+q
    def step(self,s,i):
        self.b.check();ks=self.ranked(s,i);a=self.best(s,i,ks[:CONTINUATION_TOPK])
        if a is None:a=self.best(s,i,ks[CONTINUATION_TOPK:])
        self.apply(s,i,a)
    def solution(self,s):
        assigned={i for r in s.routes for i in r}
        return {'instance':self.p['case_id'],'routes':[{'vehicle':k,'start_time':self.f.k[k]['shift_start_time'],'visits':list(r)} for k,r in enumerate(s.routes) if r],'unserved':[i for i in range(self.n) if i not in assigned]}
    def checked(self,s):
        sol=self.solution(s);sc=ev.score(self.p,sol);v=sc['verification']
        if v['total_travel_seconds']!=sum(s.costs):raise ValueError('rollout endpoint replay mismatch')
        return sc['vector'],sol
    def branch(self,s,i,k,suffix):
        a=self.best(s,i,[k])
        if a is None:return None
        child=s.clone();self.apply(child,i,a)
        for j in suffix:self.step(child,j)
        vector,solution=self.checked(child)
        return {'vehicle':k,'initial_delta':a[0],'position':a[2],'vector':vector,'solution':solution}
    def labels(self,s,i,suffix,ks):
        """No label is emitted on a truncated comparison; exact lex ties ignored."""
        branches=[]
        for k in ks:
            start=self.b.count;result=self.branch(s,i,k,suffix)
            if result is not None:branches.append(result|{'evaluations':self.b.count-start})
        pairs=[];prefs=[]
        if len(branches)>=2:
            v,a,e=self.f.pairs(i,[x['vehicle'] for x in branches],s.loads,s.routes,s.costs)
            for u,w in combinations(range(len(branches)),2):
                vu,vw=tuple(branches[u]['vector']),tuple(branches[w]['vector'])
                if vu==vw:continue
                if vw<vu:u,w=w,u
                pairs.append((v[u],a[u],e[u],a[w],e[w]));prefs.append([branches[u]['vehicle'],branches[w]['vehicle']])
        return pairs,{'visit':i,'suffix':list(suffix),'sampled_vehicles':list(ks),'prefix_routes':self.solution(s)['routes'],'branches':branches,'preferences':prefs,'pairs':len(pairs)}

def collect(p,ds,cs,seed,states=STATES,horizon=HORIZON,cap=CASE_CAP):
    start=time.perf_counter();b=Budget('evaluations',cap,safety_seconds=SAFETY_SECONDS);kernel=Kernel(p,ds,cs,b,seed);s=kernel.empty();rng=random.Random(seed)
    order=list(range(kernel.n));rng.shuffle(order)
    order.sort(key=lambda i:min((w['end'] for w in (kernel.f.v[i].get('time_windows') or []) if w.get('end') is not None),default=float('inf')))
    # Uniformly spaced decision points on one actual heuristic trajectory.
    targets={round(j*(len(order)-1)/max(1,min(states,len(order))-1)) for j in range(min(states,len(order)))}
    examples=[];records=[];incomplete=0;processed=0;reason='trajectory_complete'
    try:
        for pos,i in enumerate(order):
            b.check()
            if pos in targets:
                ks=kernel.ranked(s,i)
                if len(ks)>CANDIDATES:ks=ks[:2]+rng.sample(ks[2:],CANDIDATES-2)
                if len(ks)>=2:
                    before=b.count
                    try:ex,record=kernel.labels(s,i,order[pos+1:pos+1+horizon],ks)
                    except Exhausted:incomplete+=1;raise
                    record.update(position_in_order=pos,evaluations=b.count-before);records.append(record);examples.extend(ex)
            kernel.step(s,i);processed+=1
            if pos==max(targets,default=-1):break
    except Exhausted:reason=b.reason
    vector,_=kernel.checked(s)
    return examples,{'case_id':p['case_id'],'seed':seed,'horizon':horizon,'target_states':sorted(targets),'trajectory_processed':processed,'trajectory_vector':vector,'evaluations':b.count,'cap':cap,'seconds':time.perf_counter()-start,'stop_reason':reason,'discarded_incomplete_states':incomplete,'states':records,'pairs':len(examples)}

def coverage_fixture():
    """Cheap action uses scarce capacity; lookahead preserves it for larger demand."""
    return fleet_schema.normalize({'name':'rollout-coverage-trap','type':'cvrptw','locations':[{'lat':40,'lng':-80+i*.01} for i in range(4)],'vehicles':[{'id':'large','start_location':0,'end_location':0,'shift_start_time':0,'shift_end_time':1000,'capacity':2},{'id':'small','start_location':3,'end_location':3,'shift_start_time':0,'shift_end_time':1000,'capacity':1}], 'visits':[{'id':'small-visit','location':1,'demand':1,'duration':0,'time_windows':[{'start':0,'end':100}],'precedence':None},{'id':'large-visit','location':2,'demand':2,'duration':0,'time_windows':[{'start':0,'end':200}],'precedence':None}],'distances':[[0,1,2,10],[1,0,1,8],[2,1,0,8],[10,8,8,0]],'minimize_vehicles':False})


def nonmyopic_preferences(audit):
    count=0
    for st in audit['states']:
        delta={b['vehicle']:b['initial_delta'] for b in st['branches']}
        count+=sum(delta[pos]>delta[neg] for pos,neg in st['preferences'])
    return count
