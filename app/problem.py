"""Immutable single-depot, homogeneous fleet delivery VRPTW contract. Time/cost in integer seconds."""
import math, random, json
from pathlib import Path


def demo(region, seed, n=24):
    rng=random.Random(seed); lon,lat=(-87.63,41.88) if region=='NA' else (6.77,51.23)
    nodes=[dict(lon=lon,lat=lat,demand=0,early=0,late=36000,service=0)]
    for i in range(n):
        dx,dy=rng.gauss(0,.035),rng.gauss(0,.025)
        if region=='EU': dx+=.025*(1 if i%2 else -1)
        nodes.append(dict(lon=round(lon+dx,6),lat=round(lat+dy,6),demand=rng.randint(1,5),early=0,late=rng.choice([18000,25200,32400]),service=180))
    matrix=[[0 if a==b else max(1,round(3600*1.35*111*math.hypot((x['lon']-y['lon'])*math.cos(math.radians(lat)),x['lat']-y['lat'])/35)) for b,y in enumerate(nodes)] for a,x in enumerate(nodes)]
    return dict(id=f'{region}-demo-{seed}',region=region,source='synthetic / approximate travel seconds',public=True,nodes=nodes,matrix=matrix,capacity=20,vehicles=n, horizon=36000)


def validate_real_splits(splits):
    ids=set(); hashes=set()
    for name,region in [('train','NA'),('validation','NA'),('holdout','EU')]:
        cases=splits.get(name)
        if not isinstance(cases,list) or not cases: raise ValueError(f'Missing real data split: {name}')
        for p in cases:
            validate(p)
            prov=p.get('provenance',{})
            if p.get('region')!=region or p.get('data_kind')!='real_customer_derived' or not prov.get('source_url') or not prov.get('raw_sha256') or not prov.get('revision'):
                raise ValueError(f'Invalid real-data provenance/region: {p.get("id")}')
            if p['id'] in ids or prov['raw_sha256'] in hashes: raise ValueError('Dataset leakage: duplicate source across splits')
            ids.add(p['id']); hashes.add(prov['raw_sha256'])


def load_real_splits(root):
    # Raw JSON is deliberately returned to Gate 0; malformed case structure must be logged there.
    path=Path(root)/'real'/'dataset.json'
    if not path.is_file(): raise FileNotFoundError('Real dataset missing. Run python3 -m scripts.import_routific --accept-noncommercial after reviewing license. No synthetic fallback.')
    data=json.loads(path.read_text())
    return data


def validate(p):
    n=len(p['nodes']); assert 2<=n<=201 and p['region'] in ('NA','EU')
    assert type(p['capacity']) is int and p['capacity']>0 and type(p['vehicles']) is int and p['vehicles']>0
    assert type(p['horizon']) is int and p['horizon']>0
    assert len(p['matrix'])==n
    for i,row in enumerate(p['matrix']):
        assert len(row)==n and all(type(x) is int and x>=0 for x in row) and row[i]==0
    for i,x in enumerate(p['nodes']):
        assert -180<=x['lon']<=180 and -90<=x['lat']<=90
        assert all(type(x[k]) is int for k in ('demand','early','late','service'))
        assert 0<=x['early']<=x['late']<=p['horizon'] and 0<=x['demand']<=p['capacity'] and x['service']>=0
        if i==0: assert x['demand']==x['early']==x['service']==0 and x['late']==p['horizon']


def verify(p,routes):
    """Independent evaluator: never imports candidate code or solver. No assert-only production gates."""
    validate(p); n=len(p['nodes']); m=p['matrix']; errors=[]; seen=[]; cost=0; details=[]
    if not isinstance(routes,list) or len(routes)>p['vehicles']: return dict(feasible=False,cost=None,errors=['fleet or route type'],routes_detail=[])
    for r in routes:
        if not isinstance(r,list) or not r or any(type(i) is not int or not 1<=i<n for i in r):
            errors.append('invalid/empty route'); continue
        seen+=r; load=sum(p['nodes'][i]['demand'] for i in r); t=0; prev=0; travel=0; arrivals=[]
        if load>p['capacity']: errors.append('capacity')
        for i in r:
            x=p['nodes'][i]; travel+=m[prev][i]; t=max(t+m[prev][i],x['early']); arrivals.append(t)
            if t>x['late']: errors.append('time window')
            t+=x['service']; prev=i
        t+=m[prev][0]; travel+=m[prev][0]; cost+=travel
        if t>p['horizon']: errors.append('depot horizon')
        details.append(dict(load=load,travel=travel,return_time=t,arrivals=arrivals))
    if sorted(seen)!=list(range(1,n)): errors.append('coverage or duplicates')
    return dict(feasible=not errors,cost=cost if not errors else None,errors=errors,routes_detail=details)


def construct(p, score=None, seed=0):
    """Greedy feasible decoder. score(current,remaining,time,capacity) -> next-node scores."""
    rng=random.Random(seed); un=set(range(1,len(p['nodes']))); routes=[]; m=p['matrix']
    while un and len(routes)<p['vehicles']:
        r=[]; cur=0; t=0; cap=p['capacity']
        while un:
            ok=[]
            for i in sorted(un):
                x=p['nodes'][i]; end=max(t+m[cur][i],x['early'])+x['service']
                if x['demand']<=cap and end-x['service']<=x['late'] and end+m[i][0]<=p['horizon']: ok.append(i)
            if not ok: break
            scores=score(cur,ok,t,cap) if score else {i:-m[cur][i]+rng.random()*5 for i in ok}
            i=max(ok,key=lambda i:scores[i]); x=p['nodes'][i]; t=max(t+m[cur][i],x['early'])+x['service']; cap-=x['demand']; r.append(i); un.remove(i); cur=i
        if not r: break
        routes.append(r)
    return routes


def route_coordinates(p,r):
    ends=p.get('endpoints',{'start':p['nodes'][0],'end':p['nodes'][0]})
    return [[x['lon'],x['lat']] for x in [ends['start']]+[p['nodes'][i] for i in r]+[ends['end']] if x is not None]
