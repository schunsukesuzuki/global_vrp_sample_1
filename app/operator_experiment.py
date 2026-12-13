"""v0.8.3 fixed-cohort operator experiment and held-budget interpolation audit."""
import argparse
import hashlib
import math
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
from app import graph_neural_operator_v083 as op, graph_feature_experiment as v80, graph_representation_experiment as v81, graph_scaling_experiment as v82
from app import algorithm_selector as sel, portfolio as pf, dataset_expansion as de, expanded_benchmark as eb

VERSION='0.8.3'
CONDITIONS={'K':'scalar_linear','L':'scalar_random','M':'graph_random','N':'graph_learned'}
FULL=(1,2,3,4)
SPARSE=(1,2,4)
HELD=(3,)

def scalar(r):return [r['features'][f] for f in sel.FEATURES]
def target(r,levels):
    return [[sel.targets(r,r['measurements'][str(u)][a]) for u in levels] for a in pf.ARMS]
def budget(levels):return np.array(levels,float)/4
def seed(cid):return int.from_bytes(hashlib.sha256(f'42:{cid}'.encode()).digest()[:4],'little')

def evaluate(state,model,graph,row,levels,decisions):
    x=scalar(row);n=row['stops'];k=row['vehicles']
    draws,q,distance=op.posterior(state,model,graph,x,budget(levels),n,k,seed(row['case_id']))
    obs=[]
    for a in pf.ARMS:
        for j,u in enumerate(levels):
            quantiles=q[a,j+1][:,0]
            y=row['measurements'][str(u)][a]['unserved_count']
            obs.append({'arm':a,'units':u,'actual':y,'lo':float(quantiles[0]),'median':float(quantiles[1]),'hi':float(quantiles[2])})
    hits=[v['lo']<=v['actual']<=v['hi'] for v in obs]
    result={'case_id':row['case_id'],'group_id':row['group_id'],'origin':'new' if row['origin']=='region_extension' else 'old',
            'normalized_mae':float(np.mean([abs(v['median']-v['actual'])/n for v in obs])),
            'raw_coverage':float(np.mean(hits)),'raw_width':float(np.mean([(v['hi']-v['lo'])/n for v in obs])),
            'simultaneous_case_coverage':all(hits),'observations':obs}
    if decisions:
        if tuple(levels)!=FULL:raise ValueError('decisions require all budget levels')
        caps,reason=op.choose(model,draws,x,distance,v80.CAP)
        result.update(selected_caps=caps,reason=reason,adaptive=v80.observed(row,caps),uniform=v80.observed(row,pf.allocation(v80.CAP)),
                      nn_only=v80.observed(row,{a:v80.CAP//2 if a in ('imitation_topk','neural_topk') else 0 for a in pf.ARMS}),
                      oracle35=min(v80.observed(row,c) for c in sel.allocations(v80.CAP)))
    return result

def interpolation_summary(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['group_id']].append(r)
    return {'cases':len(rows),'groups':len(groups),
            'group_mean_mae':float(np.mean([np.mean([r['normalized_mae'] for r in rs]) for rs in groups.values()])),
            'case_mean_mae':float(np.mean([r['normalized_mae'] for r in rows])),
            'raw_marginal_coverage':float(np.mean([r['raw_coverage'] for r in rows])),
            'mean_interval_width':float(np.mean([r['raw_width'] for r in rows])),
            'raw_simultaneous_group_coverage':sum(all(r['simultaneous_case_coverage'] for r in rs) for rs in groups.values())/len(groups)}

def reference_check(ref,rows,folds):
    de.require(ref['version']=='0.8.2','expected v082 report')
    by={r['case_id']:r for r in rows};ids=set(by)
    ff={f['fold']:f for f in ref['fold_evidence']}
    de.require(len(ff)==len(folds),'reference folds mismatch')
    for f in folds:
        de.require(all(f[k]==ff[f['fold']][k] for k in ('fit_ids','calibration_dependence_ids','test_ids')),'reference partition mismatch')
    for label in 'CDEFGHIJ':
        cases=ref['experiments'][label]['cases']
        de.require(len(cases)==len(ids)==len({r['case_id'] for r in cases}) and {r['case_id'] for r in cases}==ids,'reference cohort mismatch')
        for r in cases:
            s=by[r['case_id']]
            de.require(r['group_id']==s['group_id'] and r['case_id'] in ff[r['fold']]['test_ids'],'reference group/fold mismatch')
            de.require(r['adaptive']==v80.observed(s,r['selected_caps']) and r['uniform']==v80.observed(s,pf.allocation(v80.CAP)),'reference allocation mismatch')
            de.require(r['nn_only']==v80.observed(s,{a:v80.CAP//2 if a in ('imitation_topk','neural_topk') else 0 for a in pf.ARMS}) and r['oracle35']==min(v80.observed(s,c) for c in sel.allocations(v80.CAP)),'reference baseline mismatch')

def ablation(rows,graphs,folds,reference):
    by={r['case_id']:r for r in rows};v80.validate_folds(folds,set(by),{r['case_id']:r['group_id'] for r in rows})
    reference_check(reference,rows,folds)
    all_results={k:[] for k in CONDITIONS};inter={k:[] for k in CONDITIONS};evidence=[]
    for f in folds:
        fit=[by[c] for c in f['fit_ids']];test=[by[c] for c in f['test_ids']]
        gs=[graphs[r['case_id']] for r in fit];xs=np.array([scalar(r) for r in fit]);groups=[r['group_id'] for r in fit]
        entry={k:f[k] for k in ('fold','fit_ids','calibration_dependence_ids','test_ids')}
        for mode,train_levels,test_levels,dest in [('full',FULL,FULL,all_results),('interpolation',SPARSE,HELD,inter)]:
            print('Fold',f['fold'],mode,'fit',flush=True)
            ys=np.array([target(r,train_levels) for r in fit]);start=time.perf_counter()
            state=op.fit_encoder(gs,xs,ys,groups,budget(train_levels),42+f['fold'])
            item={'train_levels':list(train_levels),'test_levels':list(test_levels),'encoder':v81.serial(state),'training_seconds':time.perf_counter()-start,'heads':{}}
            for label,kind in CONDITIONS.items():
                model=op.fit_head(state,gs,xs,ys,budget(train_levels),kind)
                item['heads'][label]=v81.serial(model)
                dest[label].extend(evaluate(state,model,graphs[r['case_id']],r,test_levels,mode=='full')|{'fold':f['fold']} for r in test)
            entry[mode]=item
        evidence.append(entry)
    out={k:reference['experiments'][k] for k in 'CDEFGHIJ'}
    for k,rs in all_results.items():
        de.require(len(rs)==len(by)==len({r['case_id'] for r in rs}),'full OOF mismatch')
        out[k]={'metrics':v80.summarize(rs),'cases':rs}
    for rs in inter.values():de.require(len(rs)==len(by)==len({r['case_id'] for r in rs}),'interpolation OOF mismatch')
    comparisons={a+'_minus_'+b:v82.compare(out[a]['cases'],out[b]['cases']) for a,b in [('M','L'),('N','M'),('N','K'),('N','C'),('N','E'),('N','I')]}
    return {'version':VERSION,'experiments':out,'interpolation':{k:{'metrics':interpolation_summary(rs),'cases':rs} for k,rs in inter.items()},
            'comparisons':comparisons,'fold_evidence':evidence,
            'limitations':['Fixed finite-sensor graph neural operator prototype: only four observed budget levels, no claim of function-space convergence or resolution invariance.',
                           'Independent restart response curves, not guaranteed monotone; no interpolation labels used for sparse-fit encoder or readout.',
                           'Scalar control K uses group-weighted scalar normalization and common scalar OOD geometry, unlike historical C; historical C-J copied, not rerun.',
                           'L vs M changes scalar-only to graph field at matched random architecture; N vs M changes supervised kernel training.',
                           'Conditional Bayesian intervals exclude encoder uncertainty, case-block covariance fixed, no joint calibration.',
                           'Exploratory exposed folds and frozen old rankers; no blind generalization or neural cross-fitting. Calibration groups reserved.',
                           'No new routes or dataset expansion; all allocations from observed four budget levels only.']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts'));p.add_argument('--training-dir',type=Path,required=True)
    p.add_argument('--profile',type=Path,required=True);p.add_argument('--new-sweep',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v80.new_output(a.output,a.root,a.training_dir,a.profile)
    de.require(not a.output.resolve().is_relative_to(a.new_sweep.resolve()) and a.output.resolve()!=a.reference.resolve(),'output overlaps evidence')
    ref=de.read(a.reference);ref_sha=de.sha(a.reference)
    old,cap,source,m,meta=v80.inputs(a.root,a.training_dir,a.profile)
    new=v80.load_new(a.new_sweep,a.training_dir,m,source,meta,a.profile)
    expected=v80.measurement_source(a.training_dir,m,source)|{'new_measurements_sha256':de.sha(a.new_sweep/'measurements.json'),'new_config_sha256':de.sha(a.new_sweep/'config.json'),'v080_reference_sha256':v81.REFERENCE_SHA,'v081_reference_sha256':v82.REFERENCE_SHA}
    de.require(ref['source']==expected,'reference provenance mismatch')
    rows,graphs=v81.rows_and_graphs(old,new,{r['case_id']:r for r in meta},a.profile)
    report=ablation(rows,graphs,m['plan']['cv_v2_train'],ref)
    report['source']=expected|{'v082_reference_sha256':ref_sha}
    report['protocol']={'conditions':CONDITIONS,'hidden':op.HIDDEN,'width':op.WIDTH,'steps':op.STEPS,'lr':op.LR,'l2':op.L2,
                        'full_train_levels':list(FULL),'sparse_train_levels':list(SPARSE),'held_levels':list(HELD),'seed':42}
    report['implementation_sha256']={Path(x.__file__).name:de.sha(Path(x.__file__)) for x in (op,v80,v81,v82)}
    report['implementation_sha256'][Path(__file__).name]=de.sha(Path(__file__))
    de.require(de.sha(a.reference)==ref_sha,'reference changed')
    a.output.parent.mkdir(parents=True,exist_ok=True);eb.write_new(a.output,report)
    print('Wrote',a.output,{k:v['metrics'] for k,v in report['experiments'].items()},flush=True)
    print('Held budget 75%:',{k:v['metrics'] for k,v in report['interpolation'].items()},flush=True)

if __name__=='__main__':main()
