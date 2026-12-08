"""Local heterogeneous graph and dynamic pair features; no dense N x N attention.
Only case-local covariates; never read a teacher route at prediction time.
"""
import math
import numpy as np

FEATURE_VERSION='fleet-graph-dynamic-v2'
BASE_VDIM=12; TOKENS=9; TOKEN_DIM=13
VDIM=TOKENS*TOKEN_DIM; KDIM=10; EDIM=14

def squash(x):return math.log1p(max(0.,float(x)))/12.
def ratios(d,c):
    a=[float(q/c[k]) if c.get(k,0)>0 else (2. if q>0 else 0.) for k,q in d.items()] if c else []
    return min(4.,max(a,default=0.)),min(4.,sum(a)/max(1,len(a)))

class Features:
    def __init__(self,p,ds,cs):
        self.p=p;self.ds=ds;self.cs=cs;self.v=p['visits'];self.k=p['fleet'];self.m=p['travel_seconds'];self.loc=[v['location'] for v in self.v];self.n=len(self.v);self.K=len(self.k)
        self.xy=np.asarray([[x['lat'],x['lng']] for x in p['locations']],dtype=np.float64);self.xy=(self.xy-self.xy.mean(axis=0))/np.maximum(self.xy.std(axis=0),.01);self.xy=np.clip(self.xy,-8,8)
        self.vrows={};self.neighbors={};self.graphrows={};self.krows=np.asarray([self.vehicle(k) for k in range(self.K)],np.float32)
    def vehicle(self,k):
        v=self.k[k];s=v.get('start_location');e=v.get('end_location');a=self.xy[s] if s is not None else (0,0);b=self.xy[e] if e is not None else (0,0);cap=self.cs[k];start=v['shift_start_time'];end=v.get('shift_end_time')
        return [*a,*b,float(s is None),float(e is None),squash(start),squash(end-start) if end is not None else 0.,float(end is None),squash(sum(cap.values()))]
    def visit(self,i):
        if i in self.vrows:return self.vrows[i]
        v=self.v[i];w=v.get('time_windows') or [];lo=[x['start'] for x in w if x.get('start') is not None];hi=[x['end'] for x in w if x.get('end') is not None];d=self.ds[i]
        # Sparse neighborhood summary (8 nearest other visits by directed travel time).
        distances=np.asarray([self.m[self.loc[i]][j] for j in self.loc],dtype=np.float64);distances[i]=np.inf
        k=min(8,self.n-1);nearest=np.argpartition(distances,k-1)[:k] if k else np.array([],dtype=int)
        nearest=sorted(nearest,key=lambda j:(distances[j],j));self.neighbors[i]=nearest
        near=distances[nearest];nd=[squash(sum(self.ds[j].values())) for j in nearest]
        a=np.asarray([*self.xy[self.loc[i]],squash(sum(d.values())),squash(max(d.values(),default=0)),squash(v['duration']),squash(min(lo,default=0)),squash(max(hi,default=0)),float(bool(w)),squash(len(w)),squash(near.mean()) if k else 0.,float(np.mean(nd)) if k else 0.,squash(near.max()) if k else 0.],np.float32)
        self.vrows[i]=a;return a
    def graph(self,i):
        if i not in self.graphrows:
            center=self.visit(i); ids=[i]+self.neighbors[i]
            x=np.zeros((TOKENS,TOKEN_DIM),np.float32)
            for row,j in enumerate(ids):x[row,:BASE_VDIM]=self.visit(j);x[row,-1]=1.
            self.graphrows[i]=x.reshape(-1)
        return self.graphrows[i]
    def pairs(self,i,ks,loads=None,routes=None,costs=None):
        v=self.v[i];j=self.loc[i];rows=[]
        for k in ks:
            vehicle=self.k[k];s=vehicle.get('start_location');e=vehicle.get('end_location');start=vehicle['shift_start_time'];end=vehicle.get('shift_end_time');a=0 if s is None else self.m[s][j];b=0 if e is None else self.m[j][e];r,avg=ratios(self.ds[i],self.cs[k]);t=start+a
            allowed=[max(t,w['start']) if w.get('start') is not None else t for w in (v.get('time_windows') or [{}]) if w.get('end') is None or (max(t,w['start']) if w.get('start') is not None else t)<=w['end']]
            finish=min(allowed)+v['duration']+b if allowed else None
            load=loads[k] if loads is not None else {}; route=routes[k] if routes is not None else []; cost=costs[k] if costs is not None else 0.
            residual={d:max(0,q-load.get(d,0)) for d,q in self.cs[k].items()};rr,ra=ratios(self.ds[i],residual)
            last=self.loc[route[-1]] if route else s; leg=0 if last is None else self.m[last][j]
            rows.append([squash(a),squash(b),r,avg,float(bool(self.cs[k])),float(bool(allowed)),float(finish is not None and (end is None or finish<=end)),squash(max(0,end-finish)) if finish is not None and end is not None else 0.,rr,ra,squash(len(route)),squash(cost),squash(leg),float(bool(route))])
        return np.repeat(self.graph(i)[None,:],len(ks),axis=0),self.krows[ks],np.asarray(rows,np.float32).reshape(-1,EDIM)
    def heuristic(self,i,ks):
        # Cheap static rank: depot detour plus demand fit and singleton shift compatibility.
        v=self.v[i];j=self.loc[i];out=[]
        for k in ks:
            z=self.k[k];a=0 if z.get('start_location') is None else self.m[z['start_location']][j];b=0 if z.get('end_location') is None else self.m[j][z['end_location']];r,_=ratios(self.ds[i],self.cs[k]);t=z['shift_start_time']+a
            starts=[max(t,w['start']) if w.get('start') is not None else t for w in (v.get('time_windows') or [{}]) if w.get('end') is None or (max(t,w['start']) if w.get('start') is not None else t)<=w['end']]
            feasible=bool(starts) and (z.get('shift_end_time') is None or min(starts)+v['duration']+b<=z['shift_end_time'])
            out.append(-(squash(a)+squash(b)+.25*r+2*(1-float(feasible))))
        return np.asarray(out,np.float32)

def teacher_examples(features,solution,rng,max_visits=256,negatives=8):
    """Imitation on interleaved prefixes of verified routes, not counterfactual Q labels."""
    full=[[] for _ in range(features.K)]
    for r in solution['routes']:full[r['vehicle']]=list(r['visits'])
    loads=[{} for _ in full]; routes=[[] for _ in full]; costs=[0. for _ in full];out=[]
    selected=list(range(sum(map(len,full))));rng.shuffle(selected);selected=set(selected[:max_visits]);t=0
    for depth in range(max(map(len,full),default=0)):
        order=list(range(features.K));rng.shuffle(order)
        for k in order:
            if depth>=len(full[k]):continue
            i=full[k][depth]
            others=[j for j in range(features.K) if j!=k and all(loads[j].get(d,0)+features.ds[i].get(d,0)<=q for d,q in features.cs[j].items())]
            if t in selected and others:
                rng.shuffle(others);ks=others[:negatives];v,a,e=features.pairs(i,[k]+ks,loads,routes,costs)
                for h in range(1,len(v)):out.append((v[0],a[0],e[0],a[h],e[h]))
            for d,q in features.ds[i].items():loads[k][d]=loads[k].get(d,0)+q
            z=features.k[k];end=z.get('end_location');loc=features.loc[i];prev=features.loc[routes[k][-1]] if routes[k] else z.get('start_location')
            if routes[k] and end is not None:costs[k]-=features.m[prev][end]
            if prev is not None:costs[k]+=features.m[prev][loc]
            if end is not None:costs[k]+=features.m[loc][end]
            routes[k].append(i);t+=1
    return out
