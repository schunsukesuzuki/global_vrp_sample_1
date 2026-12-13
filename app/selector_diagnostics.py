"""v0.7.5: read-only diagnostics for completed v0.7.4 selector evaluations."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ARMS = ('unrestricted', 'heuristic_topk', 'imitation_topk', 'neural_topk')
POLICIES = ('uniform', 'adaptive', 'nn_only') + ARMS
VERSION = '0.7.5'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector(x, size):
    require(len(x) == size and all(type(v) is int and v >= 0 for v in x), 'invalid objective vector')
    return tuple(x)


def difference(reference, candidate, names):
    for name, a, b in zip(names, reference, candidate):
        if a != b:
            return {'outcome': 'IMPROVED' if b < a else 'REGRESSED', 'metric': name, 'delta': b-a}
    return {'outcome': 'TIED', 'metric': None, 'delta': 0}


def coverage(quantiles, value):
    lo, mid, hi = quantiles
    require(all(math.isfinite(v) for v in (lo, mid, hi, value)) and lo <= mid <= hi, 'invalid predictive interval')
    return {'covered': lo <= value <= hi, 'actual': value, 'q05': lo, 'q50': mid, 'q95': hi}


def first_hit(trace, target, final, count, seconds):
    previous = None
    hit = None
    for t in trace:
        v = vector(t['objective_vector'], len(target))
        e, s = t['evaluations'], t['elapsed_seconds']
        require(type(e) is int and 0 <= e <= count and math.isfinite(s) and 0 <= s <= seconds + 1e-6, 'invalid trace counters')
        require(previous is None or (v <= previous[0] and e >= previous[1] and s >= previous[2]), 'nonmonotone trace')
        if hit is None and v <= target:
            hit = {'evaluations': e, 'elapsed_seconds': s}
        previous = (v, e, s)
    require(previous is not None and previous[0] == final, 'trace final objective mismatch')
    return {'hit': hit, 'censored': hit is None, 'observed_evaluations': count, 'observed_seconds': seconds}


def case_diagnostics(case_dir, row, cap):
    require(row['status'] == 'VERIFIED' and row['split'] == 'na_validation', 'case is not verified NA validation')
    decision = row['decision']
    require(read(case_dir/'decision_before_search.json') == decision, 'saved decision mismatch')
    require(decision['protocol'] == 'bayesian-portfolio-v1', 'wrong decision protocol')
    uniform = dict.fromkeys(ARMS, cap//4)
    expected = {'uniform': uniform, 'adaptive': decision['selected_caps'], 'nn_only': {a: cap//2 if a in ARMS[2:] else 0 for a in ARMS}}
    expected.update({a: {b: cap if a == b else 0 for b in ARMS} for a in ARMS})
    require(decision['uniform_caps'] == uniform and set(row['policies']) == set(POLICIES), 'policy set mismatch')
    names = ['unserved_count'] + (['used_vehicle_count'] if row['features']['minimize_vehicles'] else []) + ['total_travel_seconds']
    target = vector(row['policies']['uniform']['objective_vector'], len(names))
    policies, samples, hits = {}, {}, []
    for key in POLICIES:
        p = row['policies'][key]
        directory = case_dir/key
        require(read(directory/'recommendation.json') == p and p['status'] == 'VERIFIED', 'policy record mismatch')
        caps = p['allocated_evaluations']
        require(caps == expected[key] and set(caps) == set(ARMS) and all(type(b) is int and b >= 0 and b % (cap//4) == 0 for b in caps.values()) and sum(caps.values()) == p['total_cap'] == cap, 'allocation mismatch')
        require(p['objective_priority'] == names, 'objective priority mismatch')
        alternatives = {a['arm']: a for a in p['ranked_alternatives']}
        active = {a for a in ARMS if caps[a]}
        require(set(alternatives) == active and len(alternatives) == len(p['ranked_alternatives']), 'missing or duplicate arm')
        for arm in sorted(active):
            a = alternatives[arm]
            sol = read(directory/(arm+'_solution.json'))
            ver = read(directory/(arm+'_verification.json'))
            meta = sol['meta']
            v = vector(a['objective_vector'], len(names))
            require(ver['priority'] == names and tuple(ver['vector']) == v and ver['verification']['feasible'] is True and tuple(ver['verification'][name] for name in names) == v, 'stored verification mismatch')
            require(meta['objective_vector'] == list(v) and meta['budget_mode'] == 'evaluations' and meta['budget_limit'] == caps[arm] and meta['evaluations'] == a['evaluations'] and meta['algorithm_seconds'] == a['algorithm_seconds'] and meta['stop_reason'] == a['stop_reason'] != 'safety_timeout', 'arm evidence mismatch')
            require(type(a['evaluations']) is int and 0 <= a['evaluations'] <= caps[arm] and math.isfinite(a['algorithm_seconds']) and a['algorithm_seconds'] >= 0, 'invalid actual work')
            unit = caps[arm]//(cap//4)
            sample = samples.setdefault((arm, unit), {'vector': v, 'runtime': [], 'evaluations': a['evaluations']})
            require(sample['vector'] == v and sample['evaluations'] == a['evaluations'], 'same arm/budget deterministic replay mismatch')
            sample['runtime'].append(a['algorithm_seconds'])
            hits.append({'policy': key, 'arm': arm, **first_hit(meta['incumbent_trace'], target, v, a['evaluations'], a['algorithm_seconds'])})
        winner = min(active, key=lambda a: (tuple(alternatives[a]['objective_vector']), ARMS.index(a)))
        v = vector(p['objective_vector'], len(names))
        require(p['selected_arm'] == winner and tuple(alternatives[winner]['objective_vector']) == v and read(directory/'recommended_solution.json') == read(directory/(winner+'_solution.json')) and read(directory/'recommended_verification.json') == read(directory/(winner+'_verification.json')), 'recommendation winner mismatch')
        require(p['evaluations'] == sum(a['evaluations'] for a in alternatives.values()), 'policy work mismatch')
        policies[key] = {'vector': list(v), 'caps': caps, 'actual_evaluations': p['evaluations'], 'utilization': p['evaluations']/cap, 'algorithm_seconds': p['algorithm_seconds'], 'wall_seconds': p['policy_wall_seconds']}
    if expected['adaptive'] == uniform:
        require(policies['adaptive']['vector'] == policies['uniform']['vector'], 'identical allocations disagree')
    intervals = []
    for (arm, unit), sample in sorted(samples.items()):
        q = decision['posterior_predictions'][f'{arm}:{unit}']
        quantiles = q['objective_quantiles_05_50_95']
        require(len(quantiles) == 3 and all(len(x) == len(names) for x in quantiles), 'prediction shape mismatch')
        for i, name in enumerate(names):
            intervals.append({'arm': arm, 'quarter_units': unit, 'metric': name, **coverage([x[i] for x in quantiles], sample['vector'][i])})
        # Runtime is noisy: keep repeated observations, explicitly labelled.
        for actual in sample['runtime']:
            intervals.append({'arm': arm, 'quarter_units': unit, 'metric': 'algorithm_seconds', **coverage(q['runtime_seconds_quantiles_05_50_95'], actual)})
    best = min(tuple(p['vector']) for p in policies.values())
    adaptive = tuple(policies['adaptive']['vector'])
    return {'case_id': row['case_id'], 'features': row['features'], 'decision_reason': decision['reason'], 'proposed_caps': decision['proposed_caps'], 'ood_distance': decision['ood_distance'], 'ood_threshold': decision['ood_threshold'], 'proposed_p_win': decision['proposed_p_win'], 'proposed_p_loss': decision['proposed_p_loss'], 'policies': policies, 'adaptive_vs_uniform': difference(target, adaptive, names), 'regret_vs_best_of_seven': difference(best, adaptive, names), 'best_observed_policies': [k for k,p in policies.items() if tuple(p['vector']) == best], 'intervals': intervals, 'arm_time_to_uniform_final': hits}


def analyze(run_dir):
    d = Path(run_dir)
    status, cfg, summary = (read(d/f) for f in ('status.json','config.json','summary.json'))
    require(status['phase'] == 'complete' and status['done'] is True and summary['gate_pass'] is True and status['summary'] == summary and status['config'] == cfg, 'completed verified evaluation required')
    require(cfg['version'] == '0.7.4' and cfg['scope'] in ('selector_validation','selector_smoke') and cfg['budget_mode'] == 'evaluations' and cfg['holdout_accessed'] is False, 'unsupported source protocol')
    cap = cfg['limit']
    require(type(cap) is int and cap >= 100 and cap % 4 == 0, 'invalid cap')
    frozen = read(d/'frozen_dataset.json')
    digest = frozen.pop('manifest_sha256_self')
    actual = hashlib.sha256(json.dumps(frozen,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    require(digest == actual == cfg['manifest_sha256'], 'dataset digest mismatch')
    eligible = [r for r in frozen['rows'] if r['split'] == 'na_validation' and r['disposition'] == 'INCLUDED']
    planned = cfg['planned_ids']
    require(len(planned) == len(set(planned)) and set(planned) <= {r['case_id'] for r in eligible} and bool(planned), 'invalid planned cohort')
    if cfg['scope'] == 'selector_validation':
        require(set(planned) == {r['case_id'] for r in eligible}, 'incomplete validation cohort')
    source = read(d/'source_selector_manifest.json')
    require(all(source[k] == cfg[k] for k in ('manifest_sha256','model_run_id','limit','seed','topk','backend','checkpoint_format','source_hashes')), 'selector provenance mismatch')
    require(sha(d/'source_selector_model.json') == source['hashes']['selector_model.json'], 'selector model hash mismatch')
    model = read(d/'source_selector_model.json')
    require(model['protocol'] == source['protocol'] == 'bayesian-portfolio-v1' and model['cap'] == cap and model['train_ids'] == source['train_ids'], 'selector model provenance mismatch')
    require(set(source['train_ids']) == {r['case_id'] for r in frozen['rows'] if r['split'] == 'na_train' and r['disposition'] == 'INCLUDED'} and not set(source['train_ids']) & set(planned), 'train/eval cohort mismatch')
    for name,h in cfg['source_hashes'].items():
        require(Path(name).name == name and sha(d/('frozen_'+name)) == h, 'frozen source hash mismatch')
    rows = [json.loads(line) for line in (d/'case_results.jsonl').read_text().splitlines() if line.strip()]
    require(rows == status['results'] and [r['case_id'] for r in rows] == planned and status['processed'] == status['total'] == len(rows) == summary['verified_cases'], 'case inventory mismatch')
    cases = []
    for r in rows:
        cid = r['case_id']
        require(Path(cid).name == cid and cid not in ('.','..') and read(d/'cases'/cid/'result.json') == r, 'case evidence mismatch')
        cases.append(case_diagnostics(d/'cases'/cid, r, cap))
    metrics = {}
    for c in cases:
        for x in c['intervals']:
            z = metrics.setdefault(x['metric'], {'covered': 0, 'count': 0})
            z['covered'] += int(x['covered']); z['count'] += 1
    for z in metrics.values():
        z['empirical_coverage'] = z['covered']/z['count']
    return {'version': VERSION, 'scope': cfg['scope'], 'source_run': status['run_id'], 'source_summary_sha256': sha(d/'summary.json'), 'source_model_sha256': sha(d/'source_selector_model.json'), 'cases_count': len(cases), 'cap_per_policy': cap, 'adaptive_vs_uniform': dict(Counter(c['adaptive_vs_uniform']['outcome'] for c in cases)), 'regret_outcomes': dict(Counter(c['regret_vs_best_of_seven']['outcome'] for c in cases)), 'fallback_reasons': dict(Counter(c['decision_reason'] for c in cases)), 'allocation_totals': {a: sum(c['policies']['adaptive']['caps'][a] for c in cases) for a in ARMS}, 'budget_utilization': {k: sum(c['policies'][k]['actual_evaluations'] for c in cases)/(cap*len(cases)) for k in POLICIES}, 'marginal_90pct_coverage': metrics, 'cases': cases, 'limitations': ['Retrospective read-only analysis of stored independently verified records; no new route replay against raw matrices.', 'Best of seven observed policies is not an exhaustive 35-allocation or global optimum oracle.', 'Objective intervals deduplicated by case/arm/budget; runtime includes repeated executions. Observed budgets are policy-selected; descriptive coverage, not independent calibration.', 'Time-to-target is per arm, not portfolio wall time; target is uniform final objective, not identical served set.', 'NA development validation is reused; smoke is not full validation. Features are observational; no causal sensitivity or model tuning.']}


def sensitivity(run_dir, report):
    """Optional local perturbation of the frozen prediction rule, not causal effects."""
    from app import algorithm_selector as sel
    d = Path(run_dir)
    cfg = read(d/'config.json')
    require(sha(Path(sel.__file__)) == cfg['source_hashes']['algorithm_selector.py'], 'local selector source differs from frozen source')
    model = read(d/'source_selector_model.json')
    for case in report['cases']:
        row = read(d/'cases'/case['case_id']/'result.json')
        original = row['decision']
        base = dict(row['features'])
        def choose(x):
            return sel.choose(model,x,row['stops'],row['vehicles'],original['seed'])
        require(choose(base) == original, 'frozen prediction cannot be reproduced')
        results = []
        for name, scale in zip(model['feature_names'],model['scale']):
            if name == 'minimize_vehicles':
                continue
            for sign in (-1,1):
                x = dict(base)
                x[name] += sign*.5*scale
                pred = choose(x)
                results.append({'feature':name,'delta':sign*.5*scale,'selected_caps':pred['selected_caps'],'reason':pred['reason'],'proposed_p_win':pred['proposed_p_win'],'allocation_changed':pred['selected_caps'] != original['selected_caps']})
        case['local_prediction_sensitivity'] = results
    report['limitations'].append('Optional sensitivity uses one-at-a-time +/-0.5 training SD perturbations with common seeds; may leave feasible feature manifold, not causal or a new validation result.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New JSON path outside the source run directory')
    parser.add_argument('--sensitivity', action='store_true', help='Optional frozen-model feature perturbation; requires NumPy')
    args = parser.parse_args()
    require(not args.output.resolve().is_relative_to(args.run_dir.resolve()), 'output must be outside source run')
    report = analyze(args.run_dir)
    if args.sensitivity:
        sensitivity(args.run_dir, report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(f'Wrote {args.output}: {report["cases_count"]} cases; {report["adaptive_vs_uniform"]}')


if __name__ == '__main__':
    main()
