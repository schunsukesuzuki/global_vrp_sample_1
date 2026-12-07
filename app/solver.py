from time import perf_counter
from app.problem import verify


def solve(p, seconds, seed, initial=None):
    from pyvrp import Model, Solution
    from pyvrp.stop import MaxRuntime
    start=perf_counter(); model=Model(); locations=[]
    for i,x in enumerate(p['nodes']):
        loc=model.add_location(x=x['lon'], y=x['lat']); locations.append(loc)
        if i==0: model.add_depot(location=loc,tw_late=p['horizon'])
        else: model.add_client(location=loc,delivery=x['demand'],service_duration=x['service'],tw_early=x['early'],tw_late=x['late'])
    model.add_vehicle_type(num_available=p['vehicles'],capacity=p['capacity'],tw_late=p['horizon'])
    for i,a in enumerate(locations):
        for j,b in enumerate(locations): model.add_edge(a,b,distance=p['matrix'][i][j],duration=p['matrix'][i][j])
    kwargs={}
    if initial is not None:
        if not verify(p,initial)['feasible']: raise ValueError('Invalid warm start')
        kwargs['initial_solution']=Solution(model.data(),[[i-1 for i in r] for r in initial])
    result=model.solve(stop=MaxRuntime(max(.001,seconds-(perf_counter()-start))),seed=seed,display=False,**kwargs)
    routes=[[int(a.idx)+1 for a in r if a.is_client()] for r in result.best.routes()]
    metrics=verify(p,routes); metrics.update(elapsed=perf_counter()-start,solver='PyVRP ILS',routes=routes)
    return metrics
