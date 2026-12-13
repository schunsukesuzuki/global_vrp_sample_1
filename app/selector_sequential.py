"""v0.7.8: offline sequential allocation with explicit continuation/restart costs."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from app import algorithm_selector as sel, portfolio as pf, selector_calibration as cal, selector_dependence as dep

VERSION = '0.7.8'
PROBE = ('imitation_topk', 'neural_topk')
BANDWIDTH = .05
MODES = ('restart', 'ideal_continuation')
POLICIES = ('independent_conditioned', 'correlated_unconditioned', 'correlated_conditioned')


def weights(obj, observations, n, conditioned):
    """Kernel conditioning on latest revealed unserved count per arm only."""
    logw = np.zeros(len(obj[dep.KEYS[0]]))
    if conditioned:
        for a, o in observations.items():
            diff = (obj[a, o['units']][:, 0] - o['vector'][0]) / n
            logw -= .5 * (diff / BANDWIDTH)**2
    w = np.exp(logw - logw.max()); return w / w.sum()


def actions(observations, remaining, mode):
    cal.require(mode in MODES, 'unknown cost mode')
    for a in pf.ARMS:
        o = observations.get(a); old = o['units'] if o else 0
        if o and o['stop_reason'] == 'search_exhausted': continue
        # Restart from scratch: charge the whole requested cap, not its difference.
        if mode == 'restart':
            for u in range(old + 1, min(4, remaining) + 1): yield a, u, u
        elif old < 4 and remaining >= 1: yield a, old + 1, 1


def next_action(obj, observations, incumbent, n, remaining, mode, conditioned):
    """Pure policy: no measurement table or future outcomes available here."""
    w = weights(obj, observations, n, conditioned); ess = float(1 / (w @ w))
    candidates = []
    for a, u, cost in actions(observations, remaining, mode):
        x = obj[a, u]; equal = np.ones(len(w), dtype=bool); gains = []
        for j, y in enumerate(incumbent):
            gains.append(float(w @ (np.maximum(y - x[:, j], 0) * equal)) / cost)
            equal &= x[:, j] == y
        p = float(w @ sel.less(x, np.asarray(incumbent)))
        candidates.append({'arm': a, 'units': u, 'cost_units': cost, 'expected_lex_gains_per_unit': gains, 'p_improve': p})
    best = max(candidates, key=lambda c: (*c['expected_lex_gains_per_unit'], c['p_improve'], -c['cost_units']), default=None)
    if best and not any(best['expected_lex_gains_per_unit']): best = None
    return best, ess, candidates


def simulate(obj, reveal, n, mode, conditioned):
    """Only reveal chosen actions; incumbent includes every observed solution."""
    observed = {}; history = []; incumbent = None; spent = 0
    def execute(a, u, cost, decision_info):
        nonlocal incumbent, spent
        cal.require(spent + cost <= 4, 'budget exceeded')
        m = reveal(a, u); vector = list(m['objective_vector']); spent += cost
        o = {'units': u, 'vector': vector, 'stop_reason': m['stop_reason']}
        observed[a] = o; incumbent = vector if incumbent is None else min(incumbent, vector)
        history.append({'arm': a, **o, 'cost_units': cost, 'spent_units': spent, 'incumbent': list(incumbent), 'evaluations': m['evaluations'], 'algorithm_seconds': m['algorithm_seconds'], 'decision': decision_info})
    for a in PROBE: execute(a, 1, 1, {'phase': 'fixed_probe'})
    while spent < 4:
        best, ess, candidates = next_action(obj, observed, incumbent, n, 4-spent, mode, conditioned)
        if best is None: break
        execute(best['arm'], best['units'], best['cost_units'], {'phase': 'adaptive', 'ess': ess, 'candidates': candidates})
    return {'objective': incumbent, 'spent_units': spent, 'history': history,
            'stored_restart_evaluations': sum(h['evaluations'] for h in history) if mode == 'restart' else None,
            'stored_restart_algorithm_seconds': sum(h['algorithm_seconds'] for h in history) if mode == 'restart' else None}


def fixed(row, units):
    ms = [row['measurements'][str(u)][a] for a, u in units.items() if u]
    return {'objective': min(m['objective_vector'] for m in ms), 'spent_units': sum(units.values()), 'stored_restart_evaluations': sum(m['evaluations'] for m in ms), 'stored_restart_algorithm_seconds': sum(m['algorithm_seconds'] for m in ms)}


def compare(cases):
    out = {}
    for mode in MODES:
        out[mode] = {}
        for name in POLICIES:
            results = [c[mode][name] for c in cases]
            stats = {'mean_spent_units': float(np.mean([r['spent_units'] for r in results])), 'total_unserved': sum(r['objective'][0] for r in results)}
            for baseline in ('uniform', 'nn_only', 'oracle35'):
                stats['vs_'+baseline] = dict(Counter(pf.outcome(c[baseline]['objective'], r['objective']) for c,r in zip(cases,results)))
            if mode == 'restart':
                for key in ('stored_restart_evaluations','stored_restart_algorithm_seconds'): stats[key] = sum(r[key] for r in results)
            out[mode][name] = stats
    out['fixed_nn_only_vs_uniform'] = dict(Counter(pf.outcome(c['uniform']['objective'],c['nn_only']['objective']) for c in cases))
    out['baselines'] = {k: {v:sum(c[k][v] for c in cases) for v in ('stored_restart_evaluations','stored_restart_algorithm_seconds')} | {'total_unserved':sum(c[k]['objective'][0] for c in cases)} for k in ('uniform','nn_only')}
    return out


def experiment(rows, cap, seed=42):
    cal.validate_rows(rows,cap); ranked=cal.ordered(rows,f'v076-outer:{seed}'); cases=[]; folds=[]
    for i in range(cal.FOLDS):
        test=ranked[i::cal.FOLDS]; held={r['case_id'] for r in test}; pool=[r for r in ranked if r['case_id'] not in held]
        split=cal.ordered(pool,f'v076-inner:{seed}:{i}'); dr=split[:cal.CAL_SIZE]; fit=split[cal.CAL_SIZE:]; model=sel.fit(fit,cap); factor=dep.fit_factor(model,dr,seed)
        for row in test:
            obj,_,distance=dep.draws(model,row,seed); joint=dep.couple(obj,factor,dep.seed_for(seed+1,row['case_id']))
            c={'case_id':row['case_id'],'fold':i,'ood':bool(distance>model['ood_threshold'] or row['features']['minimize_vehicles'] not in model['flags']), 'uniform':fixed(row,dict.fromkeys(pf.ARMS,1)), 'nn_only':fixed(row,dict.fromkeys(PROBE,2))}
            c['oracle35']={'objective':min(fixed(row,{a:v//(cap//4) for a,v in b.items()})['objective'] for b in sel.allocations(cap))}
            def reveal(a,u): return row['measurements'][str(u)][a]
            for mode in MODES:
                c[mode]={name:simulate(samples,reveal,row['stops'],mode,conditioned) for name,samples,conditioned in zip(POLICIES,(obj,joint,joint),(True,False,True))}
            cases.append(c)
        folds.append({'fold':i,'fit_ids':model['train_ids'],'dependence_ids':factor['ids'],'test_ids':[r['case_id'] for r in test],'loadings':factor['loadings']})
    return {'version':VERSION,'seed':seed,'cap':cap,'probe':list(PROBE),'bandwidth':BANDWIDTH,'metrics':compare(cases),'cases':cases,'folds':folds,'limitations':['Primary restart mode charges full requested caps; ideal continuation assumes unverified prefix equivalence. No actual solver run or measured new wall time.','Fixed probe pair motivated by exposed NA Train; selector-level cross-fitting only.','Kernel reweighting of objective scenarios, not exact latent-factor posterior; uses unserved counts only, latest per arm, fixed bandwidth. Exhaustion is an action mask, not a likelihood.','Greedy expected lexicographic gain per nominal quarter; not optimal VOI or full horizon planning. OOD is diagnostic only; all cases evaluated.','No validation or EU evaluation; no runtime integration.']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('training_dir',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cal.require(not a.output.resolve().is_relative_to(a.training_dir.resolve()) and not a.output.exists(),'new output outside source run required')
    rows,cap,source=cal.load_training(a.training_dir);report=experiment(rows,cap,source['seed']);report['source']=source;report['implementation_sha256']=cal.sha(Path(__file__))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(f'Wrote {a.output}: {len(rows)} cases; {report["metrics"]}')


if __name__=='__main__':main()
