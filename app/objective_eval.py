"""Independent Objective B score, derived exclusively from route replay."""
from app.fleet_verify import verify


def score(p, solution):
    v = verify(p, solution)
    if not v.get('feasible'):
        raise ValueError('route verification failed: '+str(v.get('errors')))
    flag = p['source_objective']['minimize_vehicles']
    if type(flag) is not bool:
        raise ValueError('invalid objective flag')
    names = ['unserved_count'] + (['used_vehicle_count'] if flag else []) + ['total_travel_seconds']
    return {'priority': names, 'vector': [v[k] for k in names], 'verification': v}


def compare(reference, candidate):
    if reference['priority'] != candidate['priority']:
        raise ValueError('different objectives')
    a, b = tuple(reference['vector']), tuple(candidate['vector'])
    return 'IMPROVED' if b<a else 'REGRESSED' if b>a else 'TIED'
