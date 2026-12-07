"""Independent route replay over preserved source fields, no solver imports."""
from decimal import Decimal
from collections import Counter
from app.fleet_schema import quantity


def verify(p, solution):
    visits, fleet, matrix = p['visits'], p['fleet'], p['travel_seconds']
    errors=[]; seen=[]; vehicles=set(); travel=0; details=[]
    def index(i,n): return type(i) is int and 0<=i<n
    if not isinstance(solution,dict) or not isinstance(solution.get('routes'),list) or not isinstance(solution.get('unserved'),list):
        return {'feasible':False,'errors':['invalid solution structure']}
    for route in solution['routes']:
        if not isinstance(route,dict) or not index(route.get('vehicle'),len(fleet)) or not isinstance(route.get('visits'),list) or not route['visits']:
            errors.append('invalid route or vehicle');continue
        k=route['vehicle']; v=fleet[k]; ids=route['visits']
        if k in vehicles: errors.append(f'duplicate vehicle {k}')
        vehicles.add(k)
        if not all(index(i,len(visits)) for i in ids): errors.append(f'invalid visit index in vehicle {k}');continue
        seen.extend(ids)
        t=route.get('start_time'); shift=v['shift_start_time']; end=v.get('shift_end_time')
        if type(t) is not int or t<shift or (end is not None and t>end): errors.append(f'invalid start time {k}');continue
        loc=v.get('start_location'); distance=0; load=Counter(); stops=[]
        for i in ids:
            x=visits[i]; dest=x['location']; leg=0 if loc is None else matrix[loc][dest]; distance+=leg;t+=leg; arrival=t
            windows=x.get('time_windows') or [{}]; allowed=[]
            for w in windows:
                start=max(t,w['start']) if w.get('start') is not None else t
                if w.get('end') is None or start<=w['end']: allowed.append(start)
            if not allowed: errors.append(f'time window visit {i}')
            else: t=min(allowed)
            service_start=t;t+=x['duration'];loc=dest
            for dim,q in quantity(x.get('demand')).items(): load[dim]+=q
            stops.append({'visit':i,'arrival':arrival,'service_start':service_start,'departure':t})
        target=v.get('end_location')
        if target is not None: leg=matrix[loc][target];distance+=leg;t+=leg
        if end is not None and t>end: errors.append(f'shift end vehicle {k}')
        for dim,cap in quantity(v.get('capacity')).items():
            if load[dim]>cap: errors.append(f'capacity vehicle {k} dimension {dim}')
        travel+=distance;details.append({'vehicle':k,'travel_seconds':distance,'finish_time':t,'load':{d:str(q) for d,q in load.items()},'stops':stops})
    dropped=solution['unserved']
    if not all(index(i,len(visits)) for i in dropped): errors.append('invalid unserved index')
    else:
        counts=Counter(seen+dropped)
        if set(counts)!=set(range(len(visits))) or any(n!=1 for n in counts.values()): errors.append('served/unserved partition not exactly once')
    return {'feasible':not errors,'errors':errors,'served_count':len(set(seen)),'unserved_count':len(dropped),'used_vehicle_count':len(vehicles),'total_travel_seconds':travel,'all_served':not errors and not dropped,'routes':details}
