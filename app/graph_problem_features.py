"""Fixed input-only directed-neighborhood descriptors for v0.8.0."""
import math
import numpy as np

SAMPLE=128
K=8
GRAPH_FEATURES=('graph_log_nearest_seconds','graph_log_kth_seconds','graph_nearest_cv',
                'graph_reciprocal_fraction','graph_largest_weak_fraction','graph_directed_asymmetry',
                'graph_log_endpoint_seconds','graph_endpoint_present','graph_endpoint_diversity')


def features(p):
    locs=p['locations']; m=p['travel_seconds']; visits=p['visits']; fleet=p['fleet']
    # Coordinate order is invariant to index permutation when coordinates are unique.
    # Identical coordinates use source location index as a tie-break (not full invariance).
    ids=sorted({v['location'] for v in visits},key=lambda i:(locs[i]['lat'],locs[i]['lng'],i))
    if len(ids)>SAMPLE:
        ids=[ids[i*(len(ids)-1)//(SAMPLE-1)] for i in range(SAMPLE)]
    n=len(ids)
    a=np.array([[m[i][j] for j in ids] for i in ids],dtype=float)
    denom=float(a.sum())
    asym=float(np.abs(a-a.T).sum()/(2*denom)) if denom else 0.
    # Formula sum_{i<j}|a_ij-a_ji| / sum_{i<j}(a_ij+a_ji).
    # abs(a-a.T) counts both directions; denominator counts each directed edge once.
    k=min(K,n-1)
    near=kth=cv=reciprocal=0.;largest=1.
    if k:
        b=a.copy();np.fill_diagonal(b,np.inf)
        idx=np.argsort(b,axis=1,kind='stable')[:,:k]
        d=np.take_along_axis(b,idx,axis=1)
        near=float(np.median(d[:,0]));kth=float(np.median(d[:,-1]))
        mu=float(d[:,0].mean());cv=float(d[:,0].std()/mu) if mu else 0.
        adj=np.zeros((n,n),dtype=bool);adj[np.arange(n)[:,None],idx]=True
        reciprocal=float((adj&adj.T).sum()/adj.sum())
        und=adj|adj.T;remaining=set(range(n));sizes=[]
        while remaining:
            todo=[remaining.pop()];size=0
            while todo:
                i=todo.pop();size+=1
                nxt=remaining.intersection(np.flatnonzero(und[i]).tolist())
                remaining.difference_update(nxt);todo.extend(sorted(nxt))
            sizes.append(size)
        largest=max(sizes)/n
    endpoints={v[key] for v in fleet for key in ('start_location','end_location') if v.get(key) is not None}
    depot=float(np.median([min(m[d][i] for d in endpoints) for i in ids])) if endpoints else 0.
    x=[math.log1p(near),math.log1p(kth),cv,reciprocal,largest,asym,
       math.log1p(depot),float(bool(endpoints)),len(endpoints)/(2*len(fleet))]
    if not np.isfinite(x).all():raise ValueError('nonfinite graph descriptor')
    return dict(zip(GRAPH_FEATURES,x))
