"""Lossless heterogeneous source contract (audit only; never a solver input).
Scalar and named quantities are distinct. Null or absent capacity is not zero.
No virtual depot, shift clipping, demand zeroing, or matrix symmetrization.
"""
import copy, hashlib, json, math
from decimal import Decimal
from collections import Counter

VERSION='fleet-v2-audit'
SCALAR='scalar'

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def number(x): return type(x) in (int,float) and math.isfinite(x)
def integer(x): return type(x) is int

def quantity(x):
    if x is None or x=={}: return {}
    if isinstance(x,dict):
        if any(not isinstance(k,str) or not k or not number(v) or v<0 for k,v in x.items()): raise ValueError('invalid named quantity')
        return {'named:'+k:Decimal(str(v)) for k,v in x.items()}
    if not number(x) or x<0: raise ValueError('invalid scalar quantity')
    return {SCALAR:Decimal(str(x))}

def normalize(raw):
    # Store every source field, including unfamiliar extensions. No transformed matrix.
    # Source IDs may be integer or string; ordinal indices remain stable and distinct.
    return {'schema_version':VERSION,'case_id':raw['name'],'problem_type':raw['type'],
            'locations':copy.deepcopy(raw['locations']), 'visits':copy.deepcopy(raw['visits']),
            'fleet':copy.deepcopy(raw['vehicles']), 'travel_seconds':[list(row) for row in raw['distances']],
            'source_objective':{'minimize_vehicles':raw.get('minimize_vehicles')},
            'source_extras':{k:copy.deepcopy(v) for k,v in raw.items() if k not in {'name','type','locations','visits','vehicles','distances','minimize_vehicles'}},
            'objective_flag_present':'minimize_vehicles' in raw}

def restore(p):
    raw=copy.deepcopy(p['source_extras']); raw.update(name=p['case_id'],type=p['problem_type'],locations=p['locations'],visits=p['visits'],vehicles=p['fleet'],distances=p['travel_seconds'])
    if p['objective_flag_present']: raw['minimize_vehicles']=p['source_objective']['minimize_vehicles']
    return raw

def audit_mapping(raw,p):
    # Independent comparison of each core field plus full roundtrip digest, not converter replay.
    fields={'name':'case_id','type':'problem_type','locations':'locations','visits':'visits','vehicles':'fleet','distances':'travel_seconds'}
    mismatches=[k for k,v in fields.items() if raw[k]!=p[v]]
    if raw.get('minimize_vehicles')!=p['source_objective']['minimize_vehicles']: mismatches.append('minimize_vehicles')
    if digest(raw)!=digest(restore(p)): mismatches.append('roundtrip')
    return mismatches

def validate(p):
    errors=[]; unknown=[]
    loc=p['locations']; vs=p['visits']; fleet=p['fleet']; m=p['travel_seconds']
    def check(ok,msg):
        if not ok: errors.append(msg)
    def extras(x,keys,prefix): unknown.extend(prefix+'.'+str(k) for k in set(x)-keys)
    if not all(isinstance(x,list) for x in (loc,vs,fleet,m)) or not loc or not vs or not fleet: return ['missing/invalid location, visit or fleet arrays'],[]
    n=len(loc); idx=lambda v: integer(v) and 0<=v<n
    check(len(m)==n,'matrix row count');
    for i,row in enumerate(m):
        if not isinstance(row,list) or len(row)!=n: errors.append(f'matrix row {i} size');continue
        check(all(integer(x) and x>=0 for x in row),f'matrix row {i} requires nonnegative integer seconds')
        if i<n: check(row[i]==0,f'matrix diagonal {i}')
    for x in loc:
        if not isinstance(x,dict): errors.append('location object');continue
        check(number(x.get('lat')) and -90<=x['lat']<=90 and number(x.get('lng')) and -180<=x['lng']<=180,'coordinate bounds');extras(x,{'lat','lng'},'location')
    for x in vs:
        if not isinstance(x,dict): errors.append('visit object');continue
        check(idx(x.get('location')),'visit location');check(integer(x.get('duration')) and x['duration']>=0,'visit duration')
        try: quantity(x.get('demand'))
        except ValueError as e: errors.append(str(e))
        ws=x.get('time_windows')
        if ws is not None and not isinstance(ws,list): errors.append('time_windows array');continue
        for w in ws or []:
            if not isinstance(w,dict): errors.append('window object');continue
            for k in ('start','end'): check(w.get(k) is None or integer(w[k]),'window '+k)
            if integer(w.get('start')) and integer(w.get('end')): check(w['start']<=w['end'],'window order')
            extras(w,{'start','end'},'window')
        extras(x,{'id','location','duration','time_windows','demand','precedence'},'visit')
    for v in fleet:
        if not isinstance(v,dict): errors.append('vehicle object');continue
        for k in ('start_location','end_location'): check(v.get(k) is None or idx(v[k]),'vehicle '+k)
        check(integer(v.get('shift_start_time')),'shift_start_time');check(v.get('shift_end_time') is None or integer(v['shift_end_time']),'shift_end_time')
        if integer(v.get('shift_start_time')) and integer(v.get('shift_end_time')): check(v['shift_end_time']>=v['shift_start_time'],'shift order')
        try: quantity(v.get('capacity'))
        except ValueError as e: errors.append(str(e))
        extras(v,{'id','start_location','end_location','shift_start_time','shift_end_time','capacity'},'vehicle')
    for group in (vs,fleet):
        ids=[x.get('id') for x in group if isinstance(x,dict)]
        check(all(type(i) in (str,int) for i in ids),'missing/invalid source ID')
        if all(type(i) in (str,int) for i in ids): check(len(set(ids))==len(ids),'duplicate source ID')
    check(type(p['source_objective']['minimize_vehicles']) is bool,'objective flag')
    unknown.extend('source.'+k for k in p['source_extras'])
    return sorted(set(errors)),sorted(set(unknown))

def analyze(raw):
    """Return structural representation and conservative necessary conditions.
    Missing capacity dimension on ANY vehicle => unknown aggregate capacity for that dimension.
    Do not infer pickup/dropoff semantics; precedence or unknown fields disable proofs.
    """
    p=normalize(raw); errors,unknown=validate(p); mismatches=audit_mapping(raw,p)
    result={'fleet_schema_version':VERSION,'fleet_schema_status':'SCHEMA_INVALID' if errors else 'SEMANTIC_MISMATCH' if mismatches else 'PRESERVED',
            'fleet_schema_errors':errors,'fleet_mapping_mismatches':mismatches,'unmodeled_fields':unknown,
            'fleet_execution_ready':False,'fleet_feasibility_status':'NOT_CHECKED','fleet_proofs':[], 'capacity_by_dimension':{},'raw_capacity_utilization':None}
    if errors or mismatches: return p,result
    vs=p['visits']; fleet=p['fleet']; ds=[quantity(x.get('demand')) for x in vs]; cs=[quantity(x.get('capacity')) for x in fleet]
    dims=sorted({k for d in ds+cs for k in d}); dkeys={k for d in ds for k,v in d.items() if v>0}; ckeys={k for c in cs for k in c}
    signatures=[digest({k:v.get(k) for k in ('start_location','end_location','shift_start_time','shift_end_time','capacity')}) for v in fleet]
    precedence=any(x.get('precedence') is not None for x in vs); multiple=any(len(x.get('time_windows') or [])>1 for x in vs)
    mixed=(SCALAR in dkeys|ckeys and any(k!=SCALAR for k in dkeys|ckeys))
    ambiguous=bool(dkeys-ckeys) and bool(ckeys)
    result.update(fleet_type_count=len(set(signatures)),heterogeneous_fleet=len(set(signatures))>1,capacity_dimension_count=len(dims),positive_demand_preserved=sum(any(v>0 for v in d.values()) for d in ds),capacity_semantics='MIXED_OR_UNMATCHED_DIMENSIONS' if mixed or ambiguous else 'NO_CAPACITY_DEFINED' if not ckeys else 'PARTIALLY_DEFINED' if any(not c for c in cs) else 'DEFINED',
                  fleet_features={'precedence':precedence,'multiple_windows':multiple,'open_start_count':sum(v.get('start_location') is None for v in fleet),'open_end_count':sum(v.get('end_location') is None for v in fleet),'distinct_start_count':len({v.get('start_location') for v in fleet}),'distinct_end_count':len({v.get('end_location') for v in fleet})})
    proofs=[]; ratios=[]; complete=bool(dkeys) and not mixed and not ambiguous
    for k in dims:
        demand=sum((d.get(k,Decimal(0)) for d in ds),Decimal(0)); caps=[c[k] for c in cs if k in c]; full=len(caps)==len(fleet)
        capacity=sum(caps,Decimal(0)) if full else None
        ratio=float(demand/capacity) if capacity and k in dkeys and not mixed else None
        result['capacity_by_dimension'][k]={'total_demand':str(demand),'total_defined_capacity':str(sum(caps,Decimal(0))),'vehicles_with_dimension':len(caps),'all_vehicles_defined':full,'utilization':ratio}
        if k in dkeys:
            if ratio is None: complete=False
            else: ratios.append(ratio)
        if full and not mixed and not ambiguous:
            if demand>capacity: proofs.append({'kind':'aggregate_capacity','dimension':k,'demand':str(demand),'capacity':str(capacity)})
            if any(d.get(k,Decimal(0))>max(caps) for d in ds): proofs.append({'kind':'individual_capacity','dimension':k,'max_vehicle_capacity':str(max(caps))})
    result['raw_capacity_utilization']=max(ratios) if complete and ratios else None
    shifts=[v['shift_end_time']-v['shift_start_time'] for v in fleet if v.get('shift_end_time') is not None]; service=sum(x['duration'] for x in vs)
    if len(shifts)==len(fleet) and service>sum(shifts): proofs.append({'kind':'aggregate_service_time','service_seconds':service,'shift_seconds':sum(shifts)})
    # For delivery-only one-route-per-vehicle model; unknown semantics never become proofs.
    if precedence or unknown or mixed or ambiguous:
        result['fleet_feasibility_status']='NOT_CHECKED_UNMODELED_SEMANTICS'
    else:
        result['fleet_proofs']=proofs;result['fleet_feasibility_status']='PROVEN_INFEASIBLE' if proofs else 'FEASIBILITY_UNKNOWN'
    result['fleet_model_candidate']=not (precedence or multiple or unknown or mixed or ambiguous) and complete and len(fleet)>1 and bool(dkeys)
    result['fleet_source_canonical_sha256']=digest(raw)
    return p,result
