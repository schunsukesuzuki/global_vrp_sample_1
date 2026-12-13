"""v0.8.0 selector-level matched graph feature ablation on frozen sweeps."""
import argparse
import hashlib
import math
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from app import dataset_expansion as de, expanded_benchmark as eb, selector_calibration as cal
from app import algorithm_selector as sel, portfolio as pf, fleet_or, objective_eval
from app import graph_problem_features as graph, graph_selector_model as model

VERSION='0.8.0'
PIN_V2='996602641680413b78a8ad6aa91ee13755f8155394f3af6edf85fa233bc03784'
CAP=1000000
SEED=42


def new_output(path,root,training,profile):
    p=Path(path).resolve()
    forbidden=[Path(training).resolve(),Path(profile).resolve(),(Path(root)/'fleet_selections').resolve()]
    de.require(not p.exists() and not any(p.is_relative_to(f) for f in forbidden),'new output outside source inputs required')


def inputs(root,training_dir,profile):
    root=Path(root);profile=Path(profile)
    old,cap,source=cal.load_training(training_dir);cal.validate_rows(old,cap)
    path=root/'fleet_selections/frozen_dataset_v2.json';m=de.read(path)
    de.require(de.sha(path)=='7e9ca93a2e4c146a448e558d1d1890e6fdbac4f7242af7c6ef6152279e896b8f','v2 file hash mismatch')
    h=m['manifest_sha256_self']
    de.require(h==PIN_V2==de.digest({k:v for k,v in m.items() if k!='manifest_sha256_self'}),'unexpected v2 manifest')
    de.require(m['status']=='FROZEN_EXPLORATORY' and m['dataset_version']==2,'v2 not frozen')
    v1=root/'fleet_selections/frozen_dataset.json'
    de.require(de.sha(v1)==m['source']['v1_file_sha256'] and source['manifest_sha256']==m['source']['v1_self_sha256'],'v1 provenance mismatch')
    de.require(profile.name==m['source']['profile_id'] and cap==CAP and source['seed']==SEED,'unexpected profile, cap or seed')
    plan=m['plan'];rows=[r for r in plan['rows'] if r['split']=='train'];ids={r['case_id'] for r in rows}
    oldids={r['case_id'] for r in old}
    de.require(len(rows)==len(ids)==74 and ids==set(plan['splits']['train']),'train cohort mismatch')
    de.require(oldids=={r['case_id'] for r in rows if r['old_split']=='na_train'} and len(oldids)==46,'old train mismatch')
    de.require(len([r for r in rows if r['origin']=='region_extension'])==28,'new train mismatch')
    by={r['case_id']:r for r in rows}
    for r in old:
        s=by[r['case_id']]
        de.require(all(r[k]==s[k] for k in ('artifact_sha256','stops','vehicles')),'historical input mismatch')
    for key,cohort in [('cv_v1_train',oldids),('cv_v2_train',ids)]:
        validate_folds(plan[key],cohort,{r['case_id']:r['group_id'] for r in rows})
    return old,cap,source,m,rows


def validate_folds(folds,ids,groups):
    held=[]
    de.require(len(folds)==5,'five folds required')
    for fold in folds:
        blocks=[set(fold[k]) for k in ('fit_ids','calibration_dependence_ids','test_ids')]
        de.require(all(blocks) and set.union(*blocks)==set(ids) and sum(map(len,blocks))==len(ids),'case partition mismatch')
        gs=[{groups[x] for x in b} for b in blocks]
        de.require(sum(map(len,gs))==len(set.union(*gs)),'group leakage')
        held.extend(fold['test_ids'])
    de.require(len(held)==len(set(held))==len(ids) and set(held)==set(ids),'outer test coverage mismatch')


def measurement_source(training_dir,manifest,source):
    # Canonical v2 file digest is pinned independently of the v1 training archive.
    return {'version':VERSION,'v2_self_sha256':manifest['manifest_sha256_self'],
            'v2_file_sha256':'7e9ca93a2e4c146a448e558d1d1890e6fdbac4f7242af7c6ef6152279e896b8f',
            'historical_source':source,'historical_config_sha256':de.sha(Path(training_dir)/'config.json'),
            'native_protocol':'v074 frozen rankers, independent restart at four levels per arm'}


def load_new(directory,training_dir,manifest,source,rows,profile):
    d=Path(directory);cfg=de.read(d/'config.json');summary=de.read(d/'summary.json')
    expected=measurement_source(training_dir,manifest,source)
    de.require(all(cfg.get(k)==v for k,v in expected.items()),'new sweep provenance mismatch')
    historical=de.read(Path(training_dir)/'config.json')
    de.require(cfg['native_source_hashes']==historical['source_hashes'],'native source mismatch')
    for k in ('backend','checkpoint_format','mlx_version','jax_version','flax_version','optax_version'):
        if k in historical:de.require(cfg['backend'].get(k)==historical[k],'backend mismatch')
    de.require(summary['gate_pass'] is True and summary['cases']==summary['verified_cases']==28 and de.sha(d/'measurements.json')==summary['measurements_sha256'] and de.sha(d/'config.json')==summary['config_sha256'],'new sweep incomplete')
    new=de.read(d/'measurements.json');eligible={r['case_id']:r for r in rows if r['origin']=='region_extension'}
    de.require(len(new)==28 and set(r['case_id'] for r in new)==set(eligible),'new sweep cohort mismatch')
    cal.validate_rows(new,CAP)
    # Recheck every new solution, not only aggregate hashes.
    for r in new:
        cid=r['case_id'];row=eligible[cid]
        de.require(all(r[k]==row[k] for k in ('artifact_sha256','stops','vehicles')) and r==de.read(d/'cases'/cid/'result.json'),'new case evidence mismatch')
        p=eb.load_case(profile,row)
        ds,cs=fleet_or.supported(p)
        x=sel.features(p,ds,cs)
        de.require(all(math.isclose(x[k],r['features'][k],rel_tol=1e-12,abs_tol=1e-12) for k in sel.FEATURES),'new feature mismatch')
        for u in sel.LEVELS:
            for arm in pf.ARMS:
                case=d/'cases'/cid/f'budget_{u}';sol=de.read(case/(arm+'_solution.json'))
                score=objective_eval.score(p,sol);met=r['measurements'][str(u)][arm];meta=sol['meta']
                de.require(score==de.read(case/(arm+'_verification.json')) and score['vector']==met['objective_vector'],'solution replay mismatch')
                de.require(all(met[k]==score['verification'][k] for k in ('served_count','unserved_count','used_vehicle_count','total_travel_seconds','all_served')),'measurement metrics mismatch')
                de.require(meta['arm']==arm and meta['seed']==SEED and meta['topk']==historical['topk'] and meta['budget_mode']=='evaluations' and meta['budget_limit']==CAP*u//4 and all(meta[k]==met[k] for k in ('evaluations','algorithm_seconds','stop_reason')),'budget metadata mismatch')
                de.require(not(score['verification']['all_served'] and row['fleet_feasibility_status']=='PROVEN_INFEASIBLE'),'proof contradiction')
    return new


def attach_features(rows,metadata,profile):
    out=[]
    for r in rows:
        p=eb.load_case(profile,metadata[r['case_id']]);ds,cs=fleet_or.supported(p)
        # Compare floating-point scalar features with tight tolerance across environments.
        a=sel.features(p,ds,cs)
        de.require(all(math.isclose(a[k],r['features'][k],rel_tol=1e-12,abs_tol=1e-12) for k in sel.FEATURES),'scalar feature drift: '+r['case_id'])
        out.append(r|{'features':r['features']|graph.features(p),'group_id':metadata[r['case_id']]['group_id'],'origin':metadata[r['case_id']]['origin']})
    return out


def historical_folds(rows):
    ranked=cal.ordered(rows,f'v076-outer:{SEED}');folds=[]
    for i in range(5):
        test=ranked[i::5];ids={r['case_id'] for r in test}
        pool=cal.ordered([r for r in ranked if r['case_id'] not in ids],f'v076-inner:{SEED}:{i}')
        folds.append({'fold':i,'fit_ids':[r['case_id'] for r in pool[10:]],'calibration_dependence_ids':[r['case_id'] for r in pool[:10]],'test_ids':[r['case_id'] for r in test]})
    return folds


def observed(row,caps):
    return min(row['measurements'][str(caps[a]//(CAP//4))][a]['objective_vector'] for a in pf.ARMS if caps[a])


def case_eval(m,r):
    seed=int.from_bytes(hashlib.sha256(f'{SEED}:{r["case_id"]}'.encode()).digest()[:4],'little')
    decision=model.choose(m,r['features'],r['stops'],r['vehicles'],seed)
    errors=[];covered=[];width=[]
    for a in pf.ARMS:
        for u in sel.LEVELS:
            lo,mid,hi=[v[0] for v in decision['posterior_predictions'][f'{a}:{u}']['objective_quantiles_05_50_95']]
            y=r['measurements'][str(u)][a]['unserved_count'];n=r['stops']
            errors.append(abs(mid-y)/n);covered.append(lo<=y<=hi);width.append((hi-lo)/n)
    uniform=observed(r,pf.allocation(CAP))
    nn=observed(r,{a:CAP//2 if a in ('imitation_topk','neural_topk') else 0 for a in pf.ARMS})
    adaptive=observed(r,decision['selected_caps'])
    oracle=min(observed(r,c) for c in sel.allocations(CAP))
    return {'case_id':r['case_id'],'group_id':r['group_id'],'origin':'old' if r.get('origin')!='region_extension' else 'new',
            'normalized_mae':float(np.mean(errors)),'raw_coverage':float(np.mean(covered)),'raw_width':float(np.mean(width)),
            'simultaneous_case_coverage':all(covered),'selected_caps':decision['selected_caps'],'reason':decision['reason'],
            'adaptive':adaptive,'uniform':uniform,'nn_only':nn,'oracle35':oracle}


def summarize(cases):
    g=defaultdict(list)
    for c in cases:g[c['group_id']].append(c)
    return {'cases':len(cases),'groups':len(g),
            'case_mean_mae':float(np.mean([c['normalized_mae'] for c in cases])),
            'group_mean_mae':float(np.mean([np.mean([c['normalized_mae'] for c in cs]) for cs in g.values()])),
            'raw_marginal_coverage':float(np.mean([c['raw_coverage'] for c in cases])),
            'mean_interval_width':float(np.mean([c['raw_width'] for c in cases])),
            'raw_simultaneous_group_coverage':sum(all(c['simultaneous_case_coverage'] for c in cs) for cs in g.values())/len(g),
            'adaptive_vs_uniform':dict(Counter(pf.outcome(c['uniform'],c['adaptive']) for c in cases)),
            'adaptive_vs_nn_only':dict(Counter(pf.outcome(c['nn_only'],c['adaptive']) for c in cases)),
            'adaptive_vs_oracle35':dict(Counter(pf.outcome(c['oracle35'],c['adaptive']) for c in cases)),
            'unserved':{k:sum(c[k][0] for c in cases) for k in ('adaptive','uniform','nn_only','oracle35')},
            'reasons':dict(Counter(c['reason'] for c in cases))}


def evaluate(rows,folds,names):
    by={r['case_id']:r for r in rows};results=[]
    for fold in folds:
        # Use the fixed fit subset only, reserving calibration/dependence for later experiments.
        m=model.fit([by[c] for c in fold['fit_ids']],CAP,names)
        results.extend(case_eval(m,by[c])|{'fold':fold['fold']} for c in fold['test_ids'])
    de.require(len(results)==len(by)==len({c['case_id'] for c in results}),'OOF inventory mismatch')
    return {'metrics':summarize(results),'cases':results,'folds':folds,'feature_names':list(names)}


def ablation(old,new,manifest):
    plan=manifest['plan'];all_rows=old+new
    out={'A':evaluate(old,historical_folds(old),sel.FEATURES),
         'B':evaluate(old,plan['cv_v1_train'],sel.FEATURES),
         'C':evaluate(all_rows,plan['cv_v2_train'],sel.FEATURES),
         'D':evaluate(all_rows,plan['cv_v2_train'],sel.FEATURES+graph.GRAPH_FEATURES)}
    oldids={r['case_id'] for r in old}
    for k in ('C','D'):out[k]['old_case_metrics']=summarize([r for r in out[k]['cases'] if r['case_id'] in oldids])
    c={r['case_id']:r for r in out['C']['cases']}
    paired=[{'case_id':r['case_id'],'group_id':r['group_id'],'mae_delta':r['normalized_mae']-c[r['case_id']]['normalized_mae'],
             'decision_outcome':pf.outcome(c[r['case_id']]['adaptive'],r['adaptive'])} for r in out['D']['cases']]
    return {'version':VERSION,'experiments':out,'paired_graph_minus_scalar':paired,
            'limitations':['Selector-only CV: frozen rankers trained on original 46 cases; not neural cross-fitting.',
                           'A uses historical case folds; B uses group-aware folds; C changes cohort and fit size as well as folds. B/C comparison is descriptive, not isolated causal effect.',
                           'C/D identical rows, folds, priors and decision rule; feature dimension alone changes, including OOD geometry.',
                           'Raw posterior intervals only; no conformal calibration claim. Case-block residual likelihood unchanged.',
                           'No development/EU outcome access. Stored-sweep counterfactual allocation, not new live policy runs.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts'));p.add_argument('--training-dir',type=Path,required=True)
    p.add_argument('--profile',type=Path,required=True);p.add_argument('--new-sweep',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();new_output(a.output,a.root,a.training_dir,a.profile)
    de.require(not a.output.resolve().is_relative_to(a.new_sweep.resolve()),'report must be outside sweep evidence')
    old,cap,source,m,rows=inputs(a.root,a.training_dir,a.profile)
    new=load_new(a.new_sweep,a.training_dir,m,source,rows,a.profile)
    meta={r['case_id']:r for r in rows}
    old=attach_features(old,meta,a.profile);new=attach_features(new,meta,a.profile)
    result=ablation(old,new,m)
    result['source']=measurement_source(a.training_dir,m,source)|{'new_measurements_sha256':de.sha(a.new_sweep/'measurements.json'),'new_config_sha256':de.sha(a.new_sweep/'config.json')}
    result['implementation_sha256']={Path(x.__file__).name:de.sha(Path(x.__file__)) for x in (graph,model)}
    result['implementation_sha256'][Path(__file__).name]=de.sha(Path(__file__))
    a.output.parent.mkdir(parents=True,exist_ok=True);eb.write_new(a.output,result)
    print('Wrote',a.output,{k:v['metrics'] for k,v in result['experiments'].items()})


if __name__=='__main__':main()
