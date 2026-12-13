"""v0.8.1: fold-local learned graph representation vs scalar, handcrafted and random controls."""
import argparse
import hashlib
import math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from app import graph_feature_experiment as v80, graph_problem_features as g80, graph_encoder_v081 as enc, graph_selector_v081 as head
from app import expanded_benchmark as eb, dataset_expansion as de, fleet_or, algorithm_selector as sel, portfolio as pf

VERSION='0.8.1'
REFERENCE_SHA='e7010076fc508094148a63dc28929bbd1badb520220a083770b7d746d48332b9'
SEED=42


def target(row):
    return [row['measurements'][str(u)][a]['unserved_count']/row['stops'] for a in pf.ARMS for u in sel.LEVELS]


def rows_and_graphs(old,new,metadata,profile):
    rows=[];graphs={}
    for r in old+new:
        meta=metadata[r['case_id']];p=eb.load_case(profile,meta);ds,cs=fleet_or.supported(p)
        x=sel.features(p,ds,cs)
        de.require(all(math.isclose(x[k],r['features'][k],rel_tol=1e-12,abs_tol=1e-12) for k in sel.FEATURES),'scalar feature drift')
        rows.append(r|{'features':r['features']|g80.features(p),'group_id':meta['group_id'],'origin':meta['origin']})
        graphs[r['case_id']]=enc.graph_input(p)
    return rows,graphs


def evaluate_case(model,r):
    seed=int.from_bytes(hashlib.sha256(f'{SEED}:{r["case_id"]}'.encode()).digest()[:4],'little')
    d=head.choose(model,r['features'],r['stops'],r['vehicles'],seed)
    e=[];hits=[];width=[]
    for a in pf.ARMS:
        for u in sel.LEVELS:
            lo,mid,hi=[q[0] for q in d['posterior_predictions'][f'{a}:{u}']['objective_quantiles_05_50_95']]
            y=r['measurements'][str(u)][a]['unserved_count'];n=r['stops']
            e.append(abs(mid-y)/n);hits.append(lo<=y<=hi);width.append((hi-lo)/n)
    return {'case_id':r['case_id'],'group_id':r['group_id'],'origin':'new' if r['origin']=='region_extension' else 'old',
            'normalized_mae':float(np.mean(e)),'raw_coverage':float(np.mean(hits)),'raw_width':float(np.mean(width)),
            'simultaneous_case_coverage':all(hits),'selected_caps':d['selected_caps'],'reason':d['reason'],
            'adaptive':v80.observed(r,d['selected_caps']),'uniform':v80.observed(r,pf.allocation(v80.CAP)),
            'nn_only':v80.observed(r,{a:v80.CAP//2 if a in ('imitation_topk','neural_topk') else 0 for a in pf.ARMS}),
            'oracle35':min(v80.observed(r,c) for c in sel.allocations(v80.CAP))}


def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,list):return [serial(v) for v in x]
    return x


def fold_fit(fit,graphs,seed):
    ids=[r['case_id'] for r in fit]
    return enc.fit([graphs[i] for i in ids],[[r['features'][k] for k in sel.FEATURES] for r in fit],
                   [target(r) for r in fit],[r['group_id'] for r in fit],seed)


def ablation(rows,graphs,folds):
    by={r['case_id']:r for r in rows};v80.validate_folds(folds,set(by),{r['case_id']:r['group_id'] for r in rows})
    conditions={'C':sel.FEATURES,'D':sel.FEATURES+g80.GRAPH_FEATURES,
                'E':sel.FEATURES+enc.LATENT_NAMES,'F':sel.FEATURES+enc.LATENT_NAMES}
    results={k:[] for k in conditions};evidence=[]
    for f in folds:
        fit=[by[c] for c in f['fit_ids']];test=[by[c] for c in f['test_ids']]
        state=fold_fit(fit,graphs,SEED+f['fold'])
        entry={'fold':f['fold'],'fit_ids':f['fit_ids'],'calibration_dependence_ids':f['calibration_dependence_ids'],
               'test_ids':f['test_ids'],'encoder':serial(state),'embeddings':{},'heads':{}}
        for label,names in conditions.items():
            kind={'E':'random','F':'learned'}.get(label)
            def enrich(r):
                if kind is None:return r
                z=enc.encode(state,graphs[r['case_id']],kind)
                return r|{'features':r['features']|z}
            fit_rows=[enrich(r) for r in fit];test_rows=[enrich(r) for r in test]
            model=head.fit(fit_rows,v80.CAP,names)
            entry['heads'][label]=model
            if kind:entry['embeddings'][label]={r['case_id']:{k:r['features'][k] for k in enc.LATENT_NAMES} for r in fit_rows+test_rows}
            results[label].extend(evaluate_case(model,r)|{'fold':f['fold']} for r in test_rows)
        evidence.append(entry)
        print('Fold',f['fold'],'auxiliary loss',state['history'][0]['loss'],'->',state['history'][-1]['loss'],flush=True)
    out={k:{'metrics':v80.summarize(rs),'cases':rs,'feature_names':list(conditions[k]),
            'old_case_metrics':v80.summarize([r for r in rs if r['origin']=='old']),
            'new_case_metrics':v80.summarize([r for r in rs if r['origin']=='new'])} for k,rs in results.items()}
    comparisons={}
    for baseline in ('C','D','E'):
        ref={r['case_id']:r for r in results[baseline]};paired=[];groups=defaultdict(list)
        for r in results['F']:
            b=ref[r['case_id']];delta=r['normalized_mae']-b['normalized_mae'];groups[r['group_id']].append(delta)
            paired.append({'case_id':r['case_id'],'group_id':r['group_id'],'mae_delta':delta,'decision_outcome':pf.outcome(b['adaptive'],r['adaptive'])})
        gd={g:float(np.mean(d)) for g,d in groups.items()}
        comparisons['F_minus_'+baseline]={'group_mean_delta':float(np.mean(list(gd.values()))),'group_deltas':gd,
             'group_outcomes':dict(Counter('improved' if d< -1e-12 else 'worsened' if d>1e-12 else 'tied' for d in gd.values())),
             'paired':paired}
    return {'version':VERSION,'experiments':out,'comparisons':comparisons,'fold_evidence':evidence,
            'limitations':['Exploratory selector CV; frozen rankers trained on the old 46 cases; exposed folds, not blind generalization.',
                           'Encoder uses fit labels; Bayesian head conditional on learned representation, no encoder uncertainty propagation.',
                           'Fit-only group-balanced auxiliary loss, unchanged case-block Bayesian likelihood; raw intervals uncalibrated.',
                           'Single fixed seed per fold, fixed optimization schedule; no hyperparameter search.',
                           'Sampled location graph, not full graph invariant or neural operator. F/E tests training vs random initialization; F/C and F/D are representation-system comparisons.',
                           'No new routing runs or development/EU outcomes. Stored-sweep allocation only.']}


def reference_check(report,reference):
    """Check re-evaluated C/D against the recorded v080 report; fail on drift."""
    for k in ('C','D'):
        a={r['case_id']:r for r in report['experiments'][k]['cases']}
        b={r['case_id']:r for r in reference['experiments'][k]['cases']}
        de.require(a.keys()==b.keys(),'baseline cohort drift')
        for cid in a:
            x,y=a[cid],b[cid]
            for key in ('fold','group_id','selected_caps','adaptive','uniform','nn_only','oracle35','reason','simultaneous_case_coverage'):
                de.require(x[key]==y[key],f'baseline {k} {cid} {key} drift')
            for key in ('normalized_mae','raw_coverage','raw_width'):
                de.require(math.isclose(x[key],y[key],abs_tol=1e-10,rel_tol=1e-10),f'baseline {k} {cid} {key} drift')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts'));p.add_argument('--training-dir',type=Path,required=True)
    p.add_argument('--profile',type=Path,required=True);p.add_argument('--new-sweep',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v80.new_output(a.output,a.root,a.training_dir,a.profile)
    de.require(not a.output.resolve().is_relative_to(a.new_sweep.resolve()) and a.output.resolve()!=a.reference.resolve(),'output overlaps evidence')
    de.require(de.sha(a.reference)==REFERENCE_SHA,'v080 reference hash mismatch')
    reference=de.read(a.reference)
    old,cap,source,m,meta=v80.inputs(a.root,a.training_dir,a.profile)
    new=v80.load_new(a.new_sweep,a.training_dir,m,source,meta,a.profile)
    expected=v80.measurement_source(a.training_dir,m,source)|{'new_measurements_sha256':de.sha(a.new_sweep/'measurements.json'),'new_config_sha256':de.sha(a.new_sweep/'config.json')}
    de.require(reference['source']==expected,'reference source mismatch')
    rows,graphs=rows_and_graphs(old,new,{r['case_id']:r for r in meta},a.profile)
    report=ablation(rows,graphs,m['plan']['cv_v2_train'])
    reference_check(report,reference)
    report['source']=expected|{'v080_reference_sha256':REFERENCE_SHA}
    report['protocol']={'seed':SEED,'sample':enc.SAMPLE,'k':enc.K,'hidden':enc.HIDDEN,'latent':enc.LATENT,'steps':enc.STEPS,'lr':enc.LR,'l2':enc.L2,'node_features':list(enc.NODE_NAMES)}
    report['implementation_sha256']={Path(x.__file__).name:de.sha(Path(x.__file__)) for x in (enc,head,v80,g80)}
    report['implementation_sha256'][Path(__file__).name]=de.sha(Path(__file__))
    report['baseline_reproduction']='PASS'
    a.output.parent.mkdir(parents=True,exist_ok=True);eb.write_new(a.output,report)
    print('Wrote',a.output,{k:v['metrics'] for k,v in report['experiments'].items()},flush=True)


if __name__=='__main__':main()
