"""ORTEC A.2b: explicit non-geographic, finite-fleet derived task."""
import math
import numpy as np
from app import dataset_expansion as de, fleet_schema, graph_encoder_v081 as enc
from app import objective_eval, fleet_or

TASK='ortec-fixed-header-fleet-partial-coverage-v1'
require=de.require
SEED=42
SECONDS=5.0

def adapt(src,cid):
    n=src['customers']; k=src['vehicles_header']; tw=src['windows']
    p={'schema_version':TASK,'case_id':cid,'problem_type':'cvrptw',
       'coordinate_system':'ortec_planar_unlocated',
       'locations':[{'x':int(x),'y':int(y)} for x,y in src['coords']],
       'visits':[{'id':i+1,'location':i,'duration':int(src['service'][i]),
                  'demand':int(src['demand'][i]),
                  'time_windows':[{'start':int(tw[i,0]),'end':int(tw[i,1])}]} for i in range(1,n+1)],
       'fleet':[{'id':i+1,'start_location':0,'end_location':0,'capacity':src['capacity'],
                 'shift_start_time':int(tw[0,0]),'shift_end_time':int(tw[0,1])} for i in range(k)],
       'travel_seconds':src['matrix'].tolist(),'source_objective':{'minimize_vehicles':False},
       'source_extras':{},'objective_flag_present':True}
    verify_mapping(src,p,cid)
    return p

def verify_mapping(src,p,cid):
    n=src['customers'];k=src['vehicles_header'];tw=src['windows']
    require(p['schema_version']==TASK and p['case_id']==cid and p['problem_type']=='cvrptw' and
            p['coordinate_system']=='ortec_planar_unlocated' and p['source_objective']=={'minimize_vehicles':False} and
            p['source_extras']=={} and p['objective_flag_present'] is True,'task identity')
    require(len(p['locations'])==n+1 and len(p['visits'])==n and len(p['fleet'])==k,'mapping counts')
    require(all(set(x)=={'x','y'} and [x['x'],x['y']]==src['coords'][j].tolist()
                for j,x in enumerate(p['locations'])),'coordinates changed')
    require(np.array_equal(np.asarray(p['travel_seconds']),src['matrix']),'matrix changed')
    for j,v in enumerate(p['visits'],1):
        require(v=={'id':j+1,'location':j,'duration':int(src['service'][j]),'demand':int(src['demand'][j]),
                    'time_windows':[{'start':int(tw[j,0]),'end':int(tw[j,1])}]},'visit changed')
    for j,v in enumerate(p['fleet'],1):
        require(v=={'id':j,'start_location':0,'end_location':0,'capacity':src['capacity'],
                    'shift_start_time':int(tw[0,0]),'shift_end_time':int(tw[0,1])},'fleet changed')
    return True

def quantities(src,p):
    verify_mapping(src,p,p['case_id'])
    return ([fleet_schema.quantity(v['demand']) for v in p['visits']],
            [fleet_schema.quantity(v['capacity']) for v in p['fleet']])

def source_replay(src,sol,cid):
    """Independent source-array replay; visit index j maps to source node ID j+2."""
    n=src['customers'];k=src['vehicles_header'];m=src['matrix'];tw=src['windows']
    require(sol.get('instance')==cid and isinstance(sol.get('routes'),list) and
            isinstance(sol.get('unserved'),list),'solution identity')
    seen=[];used=set();travel=0
    for r in sol['routes']:
        require(isinstance(r,dict),'route structure')
        v=r.get('vehicle');vis=r.get('visits');t=r.get('start_time')
        require(type(v) is int and 0<=v<k and v not in used,'vehicle index/duplicate')
        require(isinstance(vis,list) and vis and all(type(j) is int and 0<=j<n for j in vis),'visit index')
        require(type(t) is int and tw[0,0]<=t<=tw[0,1],'depot departure')
        used.add(v);seen.extend(vis);prev=0;load=0
        for j in vis:
            i=j+1;leg=int(m[prev,i]);travel+=leg;t=max(t+leg,int(tw[i,0]))
            require(t<=tw[i,1],'service-start window')
            t+=int(src['service'][i]);load+=int(src['demand'][i]);prev=i
        leg=int(m[prev,0]);travel+=leg;t+=leg
        require(t<=tw[0,1],'depot return')
        require(load<=src['capacity'],'capacity')
    dropped=sol['unserved']
    require(all(type(j) is int and 0<=j<n for j in dropped) and
            sorted(seen+dropped)==list(range(n)),'served/unserved partition')
    return {'unserved_count':len(dropped),'used_vehicle_count':len(used),
            'total_travel_seconds':travel,'served_count':len(seen),'all_served':not dropped}

def qualification(src,p,sol):
    verify_mapping(src,p,p['case_id'])
    require(sol['solver']==fleet_or.ALGORITHM and sol['meta']['seed']==SEED and
            sol['meta']['budget_seconds']==SECONDS,'solver protocol')
    elapsed=sol['meta']['algorithm_seconds']
    require(math.isfinite(elapsed) and elapsed>=0,'runtime')
    v=source_replay(src,sol,p['case_id']);sc=objective_eval.score(p,sol)
    require(all(sc['verification'][k]==x for k,x in v.items()),'independent replay mismatch')
    require(sc['priority']==['unserved_count','total_travel_seconds'],'objective mismatch')
    return {'source_replay':v,'objective_vector':sc['vector'],'algorithm_seconds':elapsed,
            'nonempty':v['served_count']>0}

def planar_graph_input(p):
    """Unique visit locations; aggregate visits at a location, preserve directed travel.
    Deterministic coordinate sampling, source index tie-break; not full permutation invariance.
    Capacity pressure uses total local demand / total fleet capacity per named dimension.
    """
    visits=p['visits'];fleet=p['fleet'];m=p['travel_seconds'];loc=p['locations']
    grouped={}
    for v in visits:grouped.setdefault(v['location'],[]).append(v)
    require(p['coordinate_system']=='ortec_planar_unlocated','planar task required')
    ids=sorted(grouped,key=lambda i:(loc[i]['x'],loc[i]['y'],i))
    if len(ids)>enc.SAMPLE:ids=[ids[i*(len(ids)-1)//(enc.SAMPLE-1)] for i in range(enc.SAMPLE)]
    n=len(ids)
    if not n or not fleet:raise ValueError('empty problem')
    cs=[fleet_schema.quantity(v.get('capacity')) for v in fleet]
    caps={d:sum(c.get(d,0) for c in cs) for d in {d for c in cs for d in c}}
    starts={v['start_location'] for v in fleet if v.get('start_location') is not None}
    ends={v['end_location'] for v in fleet if v.get('end_location') is not None}
    a=np.array([[m[i][j] for j in ids] for i in ids],dtype=float)
    def adjacency(a):
        w=np.zeros_like(a)
        if n>1:
            b=a.copy();np.fill_diagonal(b,np.inf)
            idx=np.argsort(b,axis=1,kind='stable')[:,:min(enc.K,n-1)]
            d=np.take_along_axis(b,idx,axis=1)
            # Fixed positive travel-sensitive weights; each row sums to one.
            weights=1/(1+d/3600)
            w[np.arange(n)[:,None],idx]=weights/weights.sum(1,keepdims=True)
            nearest=d[:,0]
        else:nearest=np.zeros(n)
        return w,nearest
    out,near=adjacency(a);inc,near_in=adjacency(a.T)
    x=[]
    for j,i in enumerate(ids):
        vs=grouped[i];dem=[fleet_schema.quantity(v.get('demand')) for v in vs]
        pressure=max((float(sum(d.get(k,0) for d in dem)/v) for k,v in caps.items() if v>0),default=0.)
        eligible=sum(sum(all(d.get(k,0)<=v for k,v in c.items()) for c in cs)/len(cs) for d in dem)/len(vs)
        windows=[w['end']-w['start'] for v in vs for w in (v.get('time_windows') or []) if w.get('start') is not None and w.get('end') is not None]
        x.append([len(vs)/len(visits),math.log1p(sum(v['duration'] for v in vs)),math.log1p(pressure),eligible,
                  sum(bool(v.get('time_windows')) for v in vs)/len(vs),math.log1p(float(np.median(windows))/3600) if windows else 0.,
                  math.log1p(min(m[d][i] for d in starts)) if starts else 0.,
                  math.log1p(min(m[i][d] for d in ends)) if ends else 0.,float(bool(starts)),float(bool(ends)),
                  math.log1p(near[j]),math.log1p(near_in[j])])
    x=np.array(x,float)
    if x.shape!=(n,len(enc.NODE_NAMES)) or not np.isfinite(x).all():raise ValueError('invalid node features')
    return {'x':x,'out':out,'in':inc}


