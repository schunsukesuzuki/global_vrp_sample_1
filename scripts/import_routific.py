"""Import a strict subset of Routific public benchmark. No silent constraint dropping.
Usage: python -m scripts.import_routific /path/to/route-quality-benchmark --count 3
"""
import argparse,gzip,json,math
from pathlib import Path
from app.problem import validate

def integer(v):
    if not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or int(v)!=v: raise ValueError('non-integer quantity')
    return int(v)
def convert(raw,region):
    vs=raw['vehicles']; visits=raw['visits']; loc=raw['locations']; dist=raw['distances']; v=vs[0]
    if not 1<=len(visits)<=200 or not vs: raise ValueError('size')
    depot=v['start_location']; base=v['shift_start_time']; end=v['shift_end_time']; cap=integer(v['capacity'])
    if depot is None or end is None or base is None or cap<=0: raise ValueError('unsupported fleet')
    for a in vs:
        if (a['start_location'],a['end_location'],a['shift_start_time'],a['shift_end_time'],a['capacity'])!=(depot,depot,base,end,cap): raise ValueError('heterogeneous/open fleet')
    horizon=integer(end-base); ids=[depot]; nodes=[dict(lon=loc[depot]['lng'],lat=loc[depot]['lat'],demand=0,early=0,late=horizon,service=0)]
    for x in visits:
        if x.get('precedence') or len(x.get('time_windows',[]))>1: raise ValueError('unsupported precedence/window')
        i=x['location']; ids.append(i); tw=(x.get('time_windows') or [{}])[0]; e=tw.get('start'); l=tw.get('end'); demand=integer(x.get('demand') or 0)
        nodes.append(dict(lon=loc[i]['lng'],lat=loc[i]['lat'],demand=demand,early=max(0,integer(e-base)) if e is not None else 0,late=min(horizon,integer(l-base)) if l is not None else horizon,service=integer(x['duration'])))
    matrix=[[math.ceil(dist[i][j]) if a!=b else 0 for b,j in enumerate(ids)] for a,i in enumerate(ids)]
    p=dict(id=raw['name'],region=region,source='Routific public benchmark (CC BY-NC 4.0); OSRM / © OpenStreetMap contributors; travel-seconds objective only',public=True,nodes=nodes,matrix=matrix,capacity=cap,vehicles=len(vs),horizon=horizon,original_minimize_vehicles=raw.get('minimize_vehicles'))
    validate(p); return p

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('repo',type=Path); ap.add_argument('--count',type=int,default=3); ap.add_argument('--out',type=Path,default=Path('data')); a=ap.parse_args(); counts={'NA':0,'EU':0}; skipped=0
    for f in sorted((a.repo/'datasets/public-benchmark').rglob('*.json.gz')):
        try:
            with gzip.open(f,'rt') as fh: raw=json.load(fh)
            if raw.get('type') not in ('cvrp','cvrptw','vrptw'): continue
            x=raw['locations'][raw['visits'][0]['location']]; lon,lat=x['lng'],x['lat']; region='NA' if -170<lon<-50 and 15<lat<75 else 'EU' if -15<lon<45 and 35<lat<72 else None
            if region is None or counts[region]>=a.count: continue
            p=convert(raw,region); d=a.out/region; d.mkdir(parents=True,exist_ok=True); (d/(p['id']+'.json')).write_text(json.dumps(p)); counts[region]+=1
        except (ValueError,TypeError,AssertionError,KeyError,IndexError,OverflowError): skipped+=1
        if all(n>=a.count for n in counts.values()): break
    print('Imported',counts,'skipped incompatible',skipped)
    if not all(counts.values()): raise SystemExit('No compatible cases in one or both regions. Demo remains available; review input contract.')
if __name__=='__main__': main()
