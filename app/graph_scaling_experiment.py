"""v0.8.2: fixed-schedule graph encoder scaling and diversity control."""
import argparse
import hashlib
import math
import time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from app import graph_feature_experiment as v80, graph_representation_experiment as v81
from app import graph_encoder_v082 as enc, graph_selector_v082 as head
from app import expanded_benchmark as eb, dataset_expansion as de, algorithm_selector as sel, portfolio as pf

VERSION='0.8.2'
REFERENCE_SHA='96e224c66bd0dd2fdf3c0aa259a4fe081ca5aa87768db06762f7c6d7b7a24271'
SEED=42
CONDITIONS={'G':(12,6,False),'H':(32,16,False),'I':(32,16,True)}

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



def aux_mse(state,rows,emb,kind):
    x=np.array([[r['features'][k] for k in sel.FEATURES] for r in rows])
    y=np.array([v81.target(r) for r in rows])
    z=np.array([list(emb[r['case_id']].values()) for r in rows])
    pred=np.c_[(x-state['scalar_mean'])/state['scalar_scale'],z]@state[kind]['head']+state[kind]['bias']
    e=np.mean((pred-(y-state['target_mean'])/state['target_scale'])**2,axis=1)
    return float(enc.group_weights([r['group_id'] for r in rows])@e)

def parity(state,previous):
    # 200-step checkpoint of long-small run must reproduce v081 parameters.
    for k,v in previous['learned'].items():
        de.require(np.allclose(state['checkpoints']['200'][k],v,rtol=1e-7,atol=1e-8),'v081 checkpoint drift: '+k)
    for k in ('mean','scale','scalar_mean','scalar_scale','target_mean','target_scale'):
        de.require(np.allclose(state[k],previous[k],rtol=1e-10,atol=1e-10),'v081 normalization drift: '+k)

def compare(a,b):
    ref={r['case_id']:r for r in b};groups=defaultdict(list);paired=[]
    for r in a:
        q=ref[r['case_id']];d=r['normalized_mae']-q['normalized_mae']
        groups[r['group_id']].append(d)
        paired.append({'case_id':r['case_id'],'group_id':r['group_id'],'mae_delta':d,'decision_outcome':pf.outcome(q['adaptive'],r['adaptive'])})
    gd={g:float(np.mean(ds)) for g,ds in groups.items()}
    return {'group_mean_delta':float(np.mean(list(gd.values()))),'group_deltas':gd,
            'group_outcomes':dict(Counter('improved' if d<-1e-12 else 'worsened' if d>1e-12 else 'tied' for d in gd.values())),'paired':paired}

def check_reference(reference,folds,rows):
    de.require(reference['version']=='0.8.1' and reference['baseline_reproduction']=='PASS','wrong v081 report')
    refs={f['fold']:f for f in reference['fold_evidence']}
    ids={r['case_id'] for r in rows}
    for f in folds:
        q=refs[f['fold']]
        de.require(all(q[k]==f[k] for k in ('fit_ids','calibration_dependence_ids','test_ids')),'reference fold mismatch')
    for k in 'CDEF':
        cases=reference['experiments'][k]['cases']
        de.require(len(cases)==len(ids)==len({r['case_id'] for r in cases}) and {r['case_id'] for r in cases}==ids,'reference inventory mismatch')
    return refs

def ablation(rows,graphs,folds,reference):
    by={r['case_id']:r for r in rows}
    v80.validate_folds(folds,set(by),{r['case_id']:r['group_id'] for r in rows})
    refs=check_reference(reference,folds,rows);results={k:[] for k in 'GHIJ'};evidence=[]
    for f in folds:
        fit=[by[c] for c in f['fit_ids']];test=[by[c] for c in f['test_ids']]
        gs=[graphs[r['case_id']] for r in fit]
        scalar=[[r['features'][k] for k in sel.FEATURES] for r in fit]
        y=[v81.target(r) for r in fit];groups=[r['group_id'] for r in fit]
        entry={k:f[k] for k in ('fold','fit_ids','calibration_dependence_ids','test_ids')}
        entry['conditions']={}
        for label,(hidden,latent,reg) in CONDITIONS.items():
            print('Fold',f['fold'],'condition',label,'training',flush=True)
            start=time.perf_counter()
            state=enc.fit(gs,scalar,y,groups,SEED+f['fold'],hidden,latent,reg)
            elapsed=time.perf_counter()-start
            if label=='G':parity(state,refs[f['fold']]['encoder'])
            for k,kind in [(label,'learned')]+([('J','random')] if label=='H' else []):
                names=enc.names(latent)
                emb={r['case_id']:enc.encode(state,graphs[r['case_id']],kind) for r in fit+test}
                def enrich(r):return r|{'features':r['features']|emb[r['case_id']]}
                model=head.fit([enrich(r) for r in fit],v80.CAP,sel.FEATURES+names)
                results[k].extend(evaluate_case(model,enrich(r))|{'fold':f['fold']} for r in test)
                item={'embeddings':emb,'head':model,
                      'fit_spectrum':enc.spectrum([list(emb[r['case_id']].values()) for r in fit]),
                      'test_spectrum':enc.spectrum([list(emb[r['case_id']].values()) for r in test])}
                if kind=='learned':
                    item.update(encoder=v81.serial(state),training_seconds=elapsed,
                                fit_aux_mse=aux_mse(state,fit,emb,kind),test_aux_mse=aux_mse(state,test,emb,kind))
                entry['conditions'][k]=item
            print('Fold',f['fold'],label,'loss',state['history'][0]['loss'],'->',state['history'][-1]['loss'],flush=True)
        evidence.append(entry)
    out={k:reference['experiments'][k] for k in 'CDEF'}
    for k,rs in results.items():
        de.require(len(rs)==len(by)==len({r['case_id'] for r in rs}),'OOF inventory mismatch')
        out[k]={'metrics':v80.summarize(rs),'cases':rs,'feature_names':list(sel.FEATURES+enc.names(6 if k=='G' else 16)),
                'old_case_metrics':v80.summarize([r for r in rs if r['origin']=='old']),
                'new_case_metrics':v80.summarize([r for r in rs if r['origin']=='new'])}
    pairs=[('G','F'),('H','G'),('I','H'),('H','J'),('I','J'),('I','C'),('I','E'),('I','F')]
    return {'version':VERSION,'experiments':out,'comparisons':{a+'_minus_'+b:compare(out[a]['cases'],out[b]['cases']) for a,b in pairs},
            'fold_evidence':evidence,'historical_conditions':'CDEF copied from SHA-pinned v081 report, not rerun; G 200-step checkpoint verified against F in all folds',
            'limitations':['More optimizer steps, not more independent problems. Only 42–43 fit groups per fold.',
                           'Exploratory exposed folds; architecture decisions informed by v081. No blind test, no hyperparameter selection by test metrics.',
                           'H/G changes hidden and latent width jointly; I/H isolates diversity penalty; J is the wide random initialization.',
                           'Conditional Bayesian head ignores encoder uncertainty; raw intervals not calibrated. Single seed per fold.',
                           'Same frozen graph sampling and rankers; no new routes or development/EU outcomes. Not a neural operator.']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('artifacts'));p.add_argument('--training-dir',type=Path,required=True)
    p.add_argument('--profile',type=Path,required=True);p.add_argument('--new-sweep',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();v80.new_output(a.output,a.root,a.training_dir,a.profile)
    de.require(not a.output.resolve().is_relative_to(a.new_sweep.resolve()) and a.output.resolve()!=a.reference.resolve(),'output overlaps evidence')
    de.require(de.sha(a.reference)==REFERENCE_SHA,'v081 report hash mismatch')
    reference=de.read(a.reference)
    old,cap,source,m,meta=v80.inputs(a.root,a.training_dir,a.profile)
    new=v80.load_new(a.new_sweep,a.training_dir,m,source,meta,a.profile)
    expected=v80.measurement_source(a.training_dir,m,source)|{'new_measurements_sha256':de.sha(a.new_sweep/'measurements.json'),'new_config_sha256':de.sha(a.new_sweep/'config.json'),'v080_reference_sha256':v81.REFERENCE_SHA}
    de.require(reference['source']==expected,'reference source mismatch')
    rows,graphs=v81.rows_and_graphs(old,new,{r['case_id']:r for r in meta},a.profile)
    report=ablation(rows,graphs,m['plan']['cv_v2_train'],reference)
    report['source']=expected|{'v081_reference_sha256':REFERENCE_SHA}
    report['protocol']={'conditions':{k:list(v) for k,v in CONDITIONS.items()},'steps':enc.STEPS,'seed':SEED,'lr':enc.LR,'l2':enc.L2,'variance_floor':enc.VAR_FLOOR,'diversity_weight':1.,'checkpoints':[200,1000,2000]}
    report['implementation_sha256']={Path(x.__file__).name:de.sha(Path(x.__file__)) for x in (enc,head,v81,v80)}
    report['implementation_sha256'][Path(__file__).name]=de.sha(Path(__file__))
    a.output.parent.mkdir(parents=True,exist_ok=True);eb.write_new(a.output,report)
    print('Wrote',a.output,{k:v['metrics'] for k,v in report['experiments'].items()},flush=True)

if __name__=='__main__':main()
