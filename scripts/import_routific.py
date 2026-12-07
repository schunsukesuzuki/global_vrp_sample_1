"""Fetch/import real customer-derived Routific cases. No synthetic fallback.
Network mode fetches a pinned manifest and only size-compatible gzip files.
Local mode accepts a git checkout. Run with --accept-noncommercial after reviewing terms.
"""
import argparse, csv, gzip, hashlib, io, json, math, re, subprocess
from pathlib import Path
from urllib.request import urlopen, Request
from decimal import Decimal
from collections import Counter
from app.problem import validate

REPO='https://github.com/routific/route-quality-benchmark'
ATTR='public-benchmark dataset © Routific, licensed CC BY-NC 4.0. Produced using street network data © OpenStreetMap contributors, under the ODbL.'
TYPES={'vrp','cvrp','vrptw','cvrptw','tsp'}

def integer(v):
    if isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or int(v)!=v: raise ValueError('non-integer value')
    return int(v)

def region_of(raw):
    def classify(x):
        lon,lat=x['lng'],x['lat']
        return 'NA' if -170<lon<-50 and 15<lat<75 else 'EU' if -15<lon<45 and 35<lat<72 else None
    regions={classify(raw['locations'][v['location']]) for v in raw['visits']}
    if len(regions)!=1 or None in regions: raise ValueError('outside/mixed NA-Europe bounds')
    return regions.pop()

def convert(raw,region, max_stops=200):
    vs=raw['vehicles']; visits=raw['visits']; loc=raw['locations']; dist=raw['distances']
    if not vs or not 1<=len(visits)<=max_stops: raise ValueError('size/fleet')
    if raw.get('type','vrptw') not in TYPES: raise ValueError('unsupported VRP type')
    v=vs[0]; depot=v.get('start_location'); end_depot=v.get('end_location'); base=integer(v['shift_start_time']); end=v.get('shift_end_time'); rawcap=v.get('capacity')
    for a in vs:
        if (a.get('start_location'),a.get('end_location'),a['shift_start_time'],a.get('shift_end_time'),a.get('capacity'))!=(depot,end_depot,base,end,rawcap): raise ValueError('heterogeneous fleet')
    if any(i is not None and (type(i) is not int or not 0<=i<len(loc)) for i in (depot,end_depot)): raise ValueError('depot index')
    if len(dist)!=len(loc) or any(len(r)!=len(loc) for r in dist): raise ValueError('matrix dimensions')
    if any(x.get('precedence') is not None or len(x.get('time_windows') or [])>1 for x in visits): raise ValueError('precedence/multiple windows')
    visit_indices=[integer(x['location']) for x in visits]
    if not all(0<=i<len(loc) for i in visit_indices): raise ValueError('location index')
    # One virtual depot: outgoing arcs use the real start, incoming arcs use the real end.
    # Null endpoints are free open legs. No travel times between real visits are modified.
    ids=[depot]+visit_indices
    matrix=[[0]+[integer(dist[depot][j]) if depot is not None else 0 for j in visit_indices]]
    matrix += [[integer(dist[i][end_depot]) if end_depot is not None else 0]+[integer(dist[i][j]) for j in visit_indices] for i in visit_indices]
    if any(v<0 for row in matrix for v in row) or any(matrix[i][i]!=0 for i in range(len(ids))): raise ValueError('matrix values')
    # Equivalent reduction for unconstrained capacity or one typed dimension, not invented loads.
    notes=['Virtual depot: outgoing arcs from shared start, incoming arcs to shared end; null endpoint has zero travel cost.']
    if rawcap is None or rawcap=={}:
        cap=1; demands=[0]*len(visits); notes.append('No capacity constraint: neutral encoding (capacity=1, demands=0).')
    else:
        key=None
        if isinstance(rawcap,dict):
            if len(rawcap)!=1: raise ValueError('multi-dimensional capacity')
            key,rawcap=next(iter(rawcap.items())); notes.append('Single typed capacity dimension: '+key)
        def demand(x):
            d=x.get('demand')
            if d is None or d=={}: return 0
            if key is not None:
                if not isinstance(d,dict) or set(d)-{key}: raise ValueError('incompatible demand dimension')
                return d.get(key,0)
            if isinstance(d,dict): raise ValueError('typed demand with scalar capacity')
            return d
        ds=[Decimal(str(demand(x))) for x in visits]; c=Decimal(str(rawcap))
        if not all(d.is_finite() for d in ds+[c]) or c<=0 or any(d<0 for d in ds): raise ValueError('invalid capacity/demand')
        scale=10**max(0,*[-d.as_tuple().exponent for d in ds+[c]])
        if scale>1000000 or c*scale>100000000: raise ValueError('capacity scale too large')
        cap=int(c*scale); demands=[int(d*scale) for d in ds]
        notes.append(f'Capacity/demand integer scale: {scale}')
    # If shift end is absent, use a provably nonbinding bound for every simple route.
    if end is None:
        starts=[integer(t['start'])-base for x in visits for t in (x.get('time_windows') or []) if t.get('start') is not None]
        horizon=max(0,*starts)+sum(integer(x['duration']) for x in visits)+(len(visits)+1)*max(max(r) for r in matrix)+1
        notes.append('No shift end: finite nonbinding horizon derived from all travel/service and earliest windows.')
    else: horizon=integer(end)-base
    if horizon<=0 or horizon>100000000: raise ValueError('invalid/too-large horizon')
    anchor=depot if depot is not None else end_depot if end_depot is not None else visit_indices[0]
    nodes=[dict(lon=loc[anchor]['lng'],lat=loc[anchor]['lat'],demand=0,early=0,late=horizon,service=0)]
    for x,i,d in zip(visits,visit_indices,demands):
        tw=(x.get('time_windows') or [{}])[0]; e=tw.get('start'); l=tw.get('end')
        nodes.append(dict(lon=loc[i]['lng'],lat=loc[i]['lat'],demand=d,early=max(0,integer(e)-base) if e is not None else 0,late=min(horizon,integer(l)-base) if l is not None else horizon,service=integer(x['duration'])))
    endpoint=lambda i: None if i is None else {'lon':loc[i]['lng'],'lat':loc[i]['lat']}
    p=dict(id=raw['name'],region=region,endpoints={'start':endpoint(depot),'end':endpoint(end_depot)},source='Routific real customer-derived benchmark / OSRM modeled travel seconds / geomasked coordinates',data_kind='real_customer_derived',public=True,nodes=nodes,matrix=matrix,capacity=cap,vehicles=len(vs),horizon=horizon,original_minimize_vehicles=raw.get('minimize_vehicles'),provenance=dict(dataset='Routific public-benchmark',license='CC BY-NC 4.0',attribution=ATTR,travel_time_kind='OSRM estimate, not observed GPS duration',coordinates_kind='geomasked; not actual addresses',objective='total travel seconds only; not original fleet-minimization ranking',transformations=notes,original_type=raw.get('type'),original_shift_start=base,original_shift_end=end,original_location_indices=ids,original_end_location=end_depot,visit_ids=[x.get('id') for x in visits]))
    validate(p); return p

def fetch(url):
    with urlopen(Request(url,headers={'User-Agent':'Scientific-Logistics-Studio/0.2','Accept':'application/json, */*'}),timeout=60) as r: return r.read()

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('repo',type=Path,nargs='?'); ap.add_argument('--revision',default='main'); ap.add_argument('--train',type=int,default=2); ap.add_argument('--validation',type=int,default=2); ap.add_argument('--holdout',type=int,default=2); ap.add_argument('--max-stops',type=int,default=200); ap.add_argument('--out',type=Path,default=Path('data/real')); ap.add_argument('--accept-noncommercial',action='store_true'); ap.add_argument('--exclude-proven-infeasible',action='store_true',help='Explicitly create a new dataset excluding cases proven impossible for all-visits-required. Does not prove feasibility.'); a=ap.parse_args()
    if not a.accept_noncommercial: ap.error('Review CC BY-NC 4.0 and ODbL terms first; pass --accept-noncommercial only if authorized for your use.')
    if min(a.train,a.validation,a.holdout)<1 or not 1<=a.max_stops<=200: ap.error('positive split counts; max-stops 1..200')
    if a.repo:
        commit=subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip()
        base=a.repo/'datasets/public-benchmark'
        manifest=(base/'manifest.csv').read_bytes()
        get=lambda rel:(base/rel).read_bytes()
    else:
        if re.fullmatch('[0-9a-f]{40}',a.revision): commit=a.revision
        else: commit=json.loads(fetch('https://api.github.com/repos/routific/route-quality-benchmark/commits/'+a.revision))['sha']
        prefix=f'https://raw.githubusercontent.com/routific/route-quality-benchmark/{commit}/datasets/public-benchmark/'
        manifest=fetch(prefix+'manifest.csv'); get=lambda rel:fetch(prefix+rel)
    if not re.fullmatch('[0-9a-f]{40}',commit): raise ValueError('invalid revision')
    from app.preflight import feasibility, raw_audit
    a.out.mkdir(parents=True,exist_ok=True)
    raw_dir=a.out/'raw'; raw_dir.mkdir(exist_ok=True)
    def record(item):
        # Each decision survives subsequent failure; a new import has a distinct report.
        with audit_path.open('a',encoding='utf-8') as f: f.write(json.dumps(item,ensure_ascii=False)+'\n')
    import uuid
    audit_path=a.out/f'import_audit_{uuid.uuid4().hex[:12]}.jsonl'
    record({'event':'import_started','revision':commit,'exclude_proven_infeasible':a.exclude_proven_infeasible,'requested':{'train':a.train,'validation':a.validation,'holdout':a.holdout}})
    rows=list(csv.DictReader(io.StringIO(manifest.decode('utf-8-sig')))); rows.sort(key=lambda r:(int(r['num_visits']),r['name']))
    need={'NA':a.train+a.validation,'EU':a.holdout}; chosen={'NA':[],'EU':[]}; skipped=Counter(); seen=set()
    for r in rows:
        if all(len(chosen[k])>=n for k,n in need.items()): break
        if r['type'] not in TYPES or not 1<=int(r['num_visits'])<=a.max_stops: continue
        if not re.fullmatch(r'pb-\d+',r['name']): raise ValueError('unexpected instance name')
        rel=f"{r['type']}/{r['name']}.json.gz"
        # Download errors are not swallowed or converted into synthetic cases.
        blob=get(rel); raw=json.loads(gzip.decompress(blob)); digest=hashlib.sha256(blob).hexdigest()
        try:
            region=region_of(raw)
            if len(chosen[region])>=need[region]: continue
            p=convert(raw,region,a.max_stops)
            if p['id']!=r['name'] or digest in seen: raise ValueError('duplicate/mismatched source')
        except (ValueError,TypeError,AssertionError,KeyError,IndexError,OverflowError,ArithmeticError) as e:
            reason=str(e).split('\n')[0] or type(e).__name__
            skipped[reason]+=1; record({'event':'skipped','case_id':r['name'],'reason':reason}); continue
        p['provenance'].update(revision=commit,raw_sha256=digest,source_url=f'{REPO}/blob/{commit}/datasets/public-benchmark/{rel}')
        cache=raw_dir/f'{digest}.json.gz'
        tmp=cache.with_suffix('.tmp'); tmp.write_bytes(blob); tmp.replace(cache)
        source=raw_audit(p,raw_dir); feasible=feasibility(p)
        if source['status']!='SOURCE_REPLAY_PASS' or (a.exclude_proven_infeasible and feasible['proofs']):
            reason=source['status'] if source['status']!='SOURCE_REPLAY_PASS' else 'PROVEN_INFEASIBLE'
            skipped[reason]+=1; record({'event':'excluded','case_id':p['id'],'region':region,'source':source,'feasibility':feasible,'reason':reason}); continue
        record({'event':'selected','case_id':p['id'],'region':region,'source':source,'feasibility':feasible})
        seen.add(digest); chosen[region].append(p); print('Selected',region,p['id'],len(p['nodes'])-1,'stops',flush=True)
    if any(len(chosen[k])<n for k,n in need.items()):
        record({'event':'import_failed','selected':{k:len(v) for k,v in chosen.items()},'required':need})
        raise SystemExit(f'Insufficient compatible real cases: { {k:len(v) for k,v in chosen.items()} }; need {need}; skipped {dict(skipped)}. No data written. Try fewer cases or wider --max-stops (<=200).')
    split={'train':chosen['NA'][:a.train],'validation':chosen['NA'][a.train:],'holdout':chosen['EU']}
    from app.problem import validate_real_splits
    validate_real_splits(split)
    a.out.mkdir(parents=True,exist_ok=True)
    record({'event':'import_complete','splits':{k:[p['id'] for p in v] for k,v in split.items()},'skip_counts':dict(skipped)})
    payload=dict(schema_version=1,revision=commit,attribution=ATTR,source_manifest_sha256=hashlib.sha256(manifest).hexdigest(),selection='smallest compatible cases, deterministic by size and id; NA train/validation disjoint; Europe geographic holdout',exclude_proven_infeasible=a.exclude_proven_infeasible,import_audit=audit_path.name,import_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),skip_counts=dict(skipped),splits=split)
    # Preserve the previous dataset snapshot; no previous inputs are overwritten without a copy.
    previous=a.out/'dataset.json'
    if previous.exists():
        old=previous.read_bytes(); backup=a.out/('dataset.previous.'+hashlib.sha256(old).hexdigest()[:16]+'.json'); backup.write_bytes(old)
    tmp=a.out/'dataset.tmp'; tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2)); tmp.replace(a.out/'dataset.json')
    print('Saved',a.out/'dataset.json', {k:[p['id'] for p in v] for k,v in split.items()}); print(ATTR)
if __name__=='__main__': main()
