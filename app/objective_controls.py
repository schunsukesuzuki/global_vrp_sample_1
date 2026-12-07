"""Fabricated tiny cases; exhaustive enumeration of all assignments and orders."""
from itertools import product, permutations
from app.fleet_schema import normalize
from app.objective_eval import score


def fixtures():
    def raw(cid, flag, cap, matrix):
        return {'name':cid,'type':'cvrptw','locations':[{'lat':40,'lng':-80+i*.01} for i in range(3)],
                'vehicles':[{'id':f'v{k}','start_location':0,'end_location':0,'shift_start_time':0,'shift_end_time':1000,'capacity':cap} for k in range(2)],
                'visits':[{'id':f'x{i}','location':i,'demand':1,'duration':0,'time_windows':[],'precedence':None} for i in (1,2)],
                'distances':matrix,'minimize_vehicles':flag}
    m=[[0,1,1],[1,0,100],[1,100,0]]
    partial=raw('control-partial',True,1,m);partial['visits'][0]['demand']=2
    return [normalize(raw('control-fleet-priority',True,2,m)),normalize(raw('control-travel-priority',False,2,m)),normalize(raw('control-coverage-priority',True,1,m)),normalize(partial),normalize(raw('control-empty',True,0,m))]


def exact(p):
    n=len(p['visits']); k=len(p['fleet'])
    if n>6 or k>3:raise ValueError('tiny synthetic oracle only')
    best=None; count=0
    for assignment in product(range(-1,k), repeat=n):
        groups=[[i for i,a in enumerate(assignment) if a==j] for j in range(k)]
        for order in product(*(permutations(g) for g in groups)):
            s={'routes':[{'vehicle':j,'start_time':p['fleet'][j]['shift_start_time'],'visits':list(r)} for j,r in enumerate(order) if r],'unserved':[i for i,a in enumerate(assignment) if a==-1]}
            try: r=score(p,s)
            except ValueError:continue
            count+=1
            if best is None or r['vector']<best['vector']:best=r
    if best is None:raise ValueError('oracle found no feasible assignment')
    return {'priority':best['priority'],'vector':best['vector'],'feasible_enumerations':count}
