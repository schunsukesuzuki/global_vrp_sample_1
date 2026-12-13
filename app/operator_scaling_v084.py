"""v0.8.4 Stage C: fixed v083 operator, nested independent-group expansion."""
import argparse
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from app import dataset_expansion as de, expanded_benchmark as eb
from app import dataset_v3_sweep as sweep, graph_feature_experiment as v80
from app import graph_neural_operator_v083 as op, operator_experiment as ex
from app import graph_encoder_v081 as graph, graph_representation_experiment as v81
from app import algorithm_selector as sel, portfolio as pf, fleet_or

VERSION='0.8.4'
SIZES=('v2_only','half_new_groups','all_new_groups')
MODES={'full':(ex.FULL,ex.FULL),'interpolation':(ex.SPARSE,ex.HELD)}
PIN={'v3_file':'d53ec1a7d323f9fb81caf0a66e21aa2ee8608699eef2f48e422c144625a97d87',
     'v2_measurements':'3ea1c12a6f077e4c0c8e74f0727338e3638990b724bbdc21568d492d1217e534',
     'v2_config':'a49a59b9352d7ecf16cd26186d22b2ac20522f817139ed8bc28e98950fc28043',
     'old_measurements':'1c19f6a6f48b1fbc47838fd47e79a50ec8dd4716e70819e5545be8a9d753739b',
     'v3_measurements':'f2bc1fccc4b412805bfa15cc672621274354095e6fb60d3600ffb2a09deb2a41',
     'v3_config':'7766cb7c19a9032ffaca76d0b167c60635f26147270a4e445449898232f8ffaf',
     'v3_summary':'d776f4036bf03656aa0ef2074ccd77af6c90c85b6b70ece0f4e2a69aa0d41254'}
require=de.require

def spectrum(x,standardize=False):
    x=np.asarray(x,float)
    require(x.ndim==2 and len(x)>0 and np.isfinite(x).all(),'invalid spectrum input')
    x=x-x.mean(0)
    if standardize:
        sd=x.std(0);keep=sd>1e-12
        x=x[:,keep]/sd[keep]
    values=np.linalg.svd(x,compute_uv=False)**2
    total=float(values.sum())
    return {'rows':len(x),'columns':x.shape[1],'pc1_fraction':float(values[0]/total) if total>0 else 0.,
            'participation_ratio':float(total**2/(values@values)) if total>0 else 0.,
            'total_variance':total/max(1,len(x)-1),'singular_values_squared':values.tolist()}

def target_spectra(rows,levels):
    y=np.array([ex.target(r,levels) for r in rows])
    return {'unserved':spectrum(y[:,:,:,0].reshape(len(y),-1),True),
            'four_targets':spectrum(y.reshape(len(y),-1),True)}

def validate_plan(plan,by):
    rows={r['case_id']:r for r in plan['rows']}
    expected={c for c,r in rows.items() if r['v3_role'] in ('v2_train','new_train','new_evaluation')}
    require(set(by)==expected,'measured inventory mismatch')
    for c,r in by.items():
        require(r['group_id']==rows[c]['v3_group_id'] and r['v3_role']==rows[c]['v3_role'],'measurement group/role mismatch')
    old={c for c in by if by[c]['v3_role']=='v2_train'}
    new={c for c in by if by[c]['v3_role']=='new_train'}
    ev={c for c in by if by[c]['v3_role']=='new_evaluation'}
    require(ev==set(plan['new_evaluation_ids']) and len(ev)==len(plan['new_evaluation_ids']),'evaluation inventory mismatch')
    group=lambda ids:{by[c]['group_id'] for c in ids}
    require(not group(ev)&group(old|new),'new evaluation leakage')
    v80.validate_folds(plan['folds'],old,{c:by[c]['group_id'] for c in old})
    require(sorted(f['fold'] for f in plan['folds'])==list(range(5)),'fold identity mismatch')
    for f in plan['folds']:
        fit=set(f['fit_ids']);cal=set(f['calibration_dependence_ids']);test=set(f['test_ids'])
        sizes=f['nested_fit_ids']
        require(set(sizes)==set(SIZES),'size inventory mismatch')
        a,b,c=(set(sizes[k]) for k in SIZES)
        require(a==fit and a<=b<=c and c<=fit|new,'invalid nested fit')
        require(c==fit|{i for i in new if by[i]['group_id'] not in group(cal|test)},'full expansion mismatch')
        for k in SIZES:
            ids=sizes[k]
            require(len(ids)==len(set(ids)) and len(group(ids))==f['fit_group_counts'][k],'fit count mismatch')
            require(not group(ids)&group(cal|test|ev),'nested group leakage')
        # Whole new groups at every size (including links to existing groups).
        for ids in (b,c):
            require({i for i in new if by[i]['group_id'] in group(ids)}<=ids,'partial new group')
    return sorted(ev)

def inputs(root,training,profile,v2_sweep,v3_sweep):
    root=Path(root);training=Path(training);v2_sweep=Path(v2_sweep);v3_sweep=Path(v3_sweep)
    paths={'v3_file':root/'fleet_selections/frozen_dataset_v3.json',
           'v2_measurements':v2_sweep/'measurements.json','v2_config':v2_sweep/'config.json',
           'old_measurements':training/'training_measurements.jsonl',
           'v3_measurements':v3_sweep/'measurements.json','v3_config':v3_sweep/'config.json','v3_summary':v3_sweep/'summary.json'}
    require(all(de.sha(p)==PIN[k] for k,p in paths.items()),'reviewed input digest mismatch')
    old,cap,source,v2,meta=v80.inputs(root,training,profile)
    expanded=v80.load_new(v2_sweep,training,v2,source,meta,profile)
    new,v3=sweep.load_new(v3_sweep,root,training,profile)
    by_meta={r['case_id']:r for r in v3['plan']['rows']}
    rows=[];graphs={}
    for r in old+expanded+new:
        cid=r['case_id'];m=by_meta[cid];p=eb.load_case(profile,m);ds,cs=fleet_or.supported(p)
        x=sel.features(p,ds,cs)
        require(all(math.isclose(x[k],r['features'][k],rel_tol=1e-12,abs_tol=1e-12) for k in sel.FEATURES),'scalar drift')
        rows.append(r|{'group_id':m['v3_group_id'],'v3_role':m['v3_role'],'origin':m['origin'],
                       'raw_type':m['raw_type'],'region':m['region']})
        graphs[cid]=graph.graph_input(p)
    require(len(rows)==210 and len(graphs)==210,'measured cohort mismatch')
    ev=validate_plan(v3['plan'],{r['case_id']:r for r in rows})
    return rows,graphs,v3,paths

def latent(state,kind,rows,graphs,levels):
    z=np.stack([op.field(state,graphs[r['case_id']],ex.scalar(r),ex.budget(levels),kind) for r in rows])
    return {'case_ids':[r['case_id'] for r in rows],'levels':list(levels),'fields':z.tolist(),
            'per_query':{str(u):spectrum(z[:,j,:]) for j,u in enumerate(levels)},
            'case_joint':spectrum(z.reshape(len(rows),-1)),
            'pooled_case_query':spectrum(z.reshape(-1,z.shape[-1]))}

def costs(row,caps):
    ms=[row['measurements'][str(caps[a]//(v80.CAP//4))][a] for a in pf.ARMS if caps[a]]
    return {'evaluations':sum(m['evaluations'] for m in ms),'algorithm_seconds':sum(m['algorithm_seconds'] for m in ms)}

def evaluate(state,model,g,row,levels,full,fold):
    r=ex.evaluate(state,model,g,row,levels,full)
    r.update(origin=row['origin'],v3_role=row['v3_role'],raw_type=row['raw_type'],region=row['region'],fold=fold)
    norm=state['normalization'];s=(np.asarray(ex.scalar(row))-norm['scalar_mean'])/norm['scalar_scale']
    r['ood_distance']=float(np.sqrt(((model['fit_scalar_z']-s)**2).mean(1)).min())
    r['ood_threshold']=model['ood_threshold']
    if full:
        r['costs']={'adaptive':costs(row,r['selected_caps']),'uniform':costs(row,pf.allocation(v80.CAP)),
                    'nn_only':costs(row,{a:v80.CAP//2 if a in ('imitation_topk','neural_topk') else 0 for a in pf.ARMS})}
    return r

def summarize(rs,full):
    m=v80.summarize(rs) if full else ex.interpolation_summary(rs)
    if full:
        m['costs']={k:{q:sum(r['costs'][k][q] for r in rs) for q in ('evaluations','algorithm_seconds')} for k in ('adaptive','uniform','nn_only')}
    return m

def compare(a,b):
    by={r['case_id']:r for r in b};require(len(a)==len(by)==len({r['case_id'] for r in a}) and {r['case_id'] for r in a}==set(by),'paired inventory mismatch')
    g=defaultdict(list)
    for r in a:
        q=by[r['case_id']];require(r['group_id']==q['group_id'],'paired group mismatch')
        g[r['group_id']].append(r['normalized_mae']-q['normalized_mae'])
    ds={k:float(np.mean(v)) for k,v in g.items()}
    return {'group_mean_delta':float(np.mean(list(ds.values()))),'group_deltas':ds,
            'group_outcomes':dict(Counter('improved' if d<-1e-12 else 'worsened' if d>1e-12 else 'tied' for d in ds.values()))}

def mean_metrics(metrics):
    # Repeat predictions of same 27 cases from five different fitted models:
    # average per-fold numeric metrics, never pool repeated cases as independent.
    return {k:float(np.mean([m[k] for m in metrics])) for k,v in metrics[0].items() if isinstance(v,(int,float)) and k not in ('cases','groups')}

def run(rows,graphs,plan):
    by={r['case_id']:r for r in rows};ev=validate_plan(plan,by)
    evidence=[];results={size:{mode:{label:{'old':[],'new':[]} for label in ex.CONDITIONS} for mode in MODES} for size in SIZES}
    for f in plan['folds']:
        fold=f['fold'];test=[by[c] for c in f['test_ids']];held=[by[c] for c in ev]
        for size in SIZES:
            fit=[by[c] for c in f['nested_fit_ids'][size]]
            gs=[graphs[r['case_id']] for r in fit];xs=np.array([ex.scalar(r) for r in fit]);groups=[r['group_id'] for r in fit]
            for mode,(train_levels,test_levels) in MODES.items():
                print('Fold',fold,size,mode,'fit cases',len(fit),'groups',len(set(groups)),flush=True)
                ys=np.array([ex.target(r,train_levels) for r in fit]);start=time.perf_counter()
                state=op.fit_encoder(gs,xs,ys,groups,ex.budget(train_levels),42+fold)
                item={'fold':fold,'size':size,'mode':mode,'fit_ids':[r['case_id'] for r in fit],
                      'fit_groups':len(set(groups)),'train_levels':list(train_levels),'test_levels':list(test_levels),
                      'target_spectra':target_spectra(fit,train_levels),'encoder':v81.serial(state),
                      'encoder_seconds':time.perf_counter()-start,'heads':{},'latent':{}}
                for label,kind in ex.CONDITIONS.items():
                    model=op.fit_head(state,gs,xs,ys,ex.budget(train_levels),kind)
                    item['heads'][label]=v81.serial(model)
                    if label!='K':
                        item['latent'][label]={'fit':latent(state,kind,fit,graphs,train_levels),
                                               'old_test':latent(state,kind,test,graphs,test_levels),
                                               'new_evaluation':latent(state,kind,held,graphs,test_levels)}
                    dst=results[size][mode][label]
                    dst['old'].extend(evaluate(state,model,graphs[r['case_id']],r,test_levels,mode=='full',fold) for r in test)
                    dst['new'].append([evaluate(state,model,graphs[r['case_id']],r,test_levels,mode=='full',fold) for r in held])
                evidence.append(item)
    out={}
    old_ids={r['case_id'] for r in rows if r['v3_role']=='v2_train'}
    for size in SIZES:
        out[size]={}
        for mode in MODES:
            full=mode=='full';conditions={}
            for label in ex.CONDITIONS:
                d=results[size][mode][label];old=d['old'];new=d['new']
                require(len(old)==len(old_ids)==len({r['case_id'] for r in old}) and {r['case_id'] for r in old}==old_ids,'old OOF mismatch')
                require(len(new)==5 and all(len(rs)==len(ev) and {r['case_id'] for r in rs}==set(ev) for rs in new),'new evaluation mismatch')
                ms=[summarize(rs,full) for rs in new]
                conditions[label]={'old_oof':{'metrics':summarize(old,full),'cases':old},
                                   'new_evaluation':{'fold_metrics':ms,'mean_fold_metrics':mean_metrics(ms),'fold_cases':new,'unique_cases':len(ev)}}
            contrasts={}
            for a,b in [('N','K'),('N','M'),('N','L'),('M','L'),('L','K')]:
                x,y=conditions[a],conditions[b]
                pairs=[compare(i,j) for i,j in zip(x['new_evaluation']['fold_cases'],y['new_evaluation']['fold_cases'])]
                contrasts[a+'_minus_'+b]={'old_oof':compare(x['old_oof']['cases'],y['old_oof']['cases']),
                                         'new_evaluation_by_fold':pairs,'new_mean_fold_delta':float(np.mean([p['group_mean_delta'] for p in pairs]))}
            out[size][mode]={'conditions':conditions,'contrasts':contrasts}
    scaling={}
    for mode in MODES:
        scaling[mode]={}
        for label in ex.CONDITIONS:
            a=out[SIZES[0]][mode]['conditions'][label];b=out[SIZES[-1]][mode]['conditions'][label]
            pairs=[compare(i,j) for i,j in zip(b['new_evaluation']['fold_cases'],a['new_evaluation']['fold_cases'])]
            scaling[mode][label]={'all_minus_v2_old_oof':compare(b['old_oof']['cases'],a['old_oof']['cases']),
                                  'all_minus_v2_new_by_fold':pairs,'new_mean_fold_delta':float(np.mean([p['group_mean_delta'] for p in pairs]))}
    return {'version':VERSION,'results':out,'scaling':scaling,'fit_evidence':evidence,
            'limitations':['Screened groups, not proven independent customers; size and regime diversity confounded.',
                           'Old held groups are selector-level evaluation with historically trained rankers, not full-pipeline cross-fitting.',
                           'New evaluation previously exposed in descriptive summaries. Five repeated evaluations of 27 cases, not 135 independent cases.',
                           'Uncalibrated conditional Bayesian intervals; encoder uncertainty excluded. Sparse protocol excludes 75% labels from fit.',
                           'Decision and cost results replay stored sweeps, not live adaptive execution or equal wall-clock budgets.',
                           'Latent spectra unweighted, raw pooled fields before readout normalization; case-query pooling may reflect query variation.']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts'))
    for name in ('training-dir','profile','v2-sweep','v3-sweep','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--check-only',action='store_true');a=p.parse_args()
    v80.new_output(a.output,a.root,a.training_dir,a.profile)
    require(not any(a.output.resolve().is_relative_to(d.resolve()) for d in (a.v2_sweep,a.v3_sweep)),'output overlaps sweep')
    rows,graphs,v3,paths=inputs(a.root,a.training_dir,a.profile,a.v2_sweep,a.v3_sweep)
    print('Input gate PASS: 210 measured cases, 3360 observations; replayed both expanded sweeps',flush=True)
    if a.check_only:return
    report=run(rows,graphs,v3['plan'])
    require(all(de.sha(p)==PIN[k] for k,p in paths.items()),'input changed during experiment')
    repo=Path(__file__).resolve().parent.parent
    files=[Path(x.__file__).resolve() for x in (op,ex,graph,v81,v80,sweep,sel,pf,fleet_or,de,eb)]
    files+=[Path(__file__).resolve(),repo/'worker/dataset_v3_sweep.py',repo/'app/objective_eval.py',repo/'app/fleet_verify.py']
    report['source']=PIN|{'v3_self':v3['manifest_sha256_self'],'proposal':v3['proposal_sha256']}
    report['implementation_sha256']={str(f.relative_to(repo)):de.sha(f) for f in files}
    report['protocol']={'conditions':ex.CONDITIONS,'sizes':list(SIZES),'modes':{k:[list(a),list(b)] for k,(a,b) in MODES.items()},
                        'steps':op.STEPS,'hidden':op.HIDDEN,'width':op.WIDTH,'lr':op.LR,'l2':op.L2,'seed':42,'numpy':np.__version__}
    a.output.parent.mkdir(parents=True,exist_ok=True);eb.write_new(a.output,report)
    for size in SIZES:
        for mode in MODES:
            print(size,mode,{k:{'old':v['old_oof']['metrics']['group_mean_mae'],'new_mean':v['new_evaluation']['mean_fold_metrics']['group_mean_mae']} for k,v in report['results'][size][mode]['conditions'].items()},flush=True)
    print('Wrote',a.output,'SHA256:',de.sha(a.output),flush=True)

if __name__=='__main__':main()
