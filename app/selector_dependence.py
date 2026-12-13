"""v0.7.7: matched-marginal shared-factor copula experiment, CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
from app import algorithm_selector as sel, portfolio as pf, selector_calibration as cal

VERSION = '0.7.7'
SHRINKAGE = .20
KEYS = [(a,u) for a in pf.ARMS for u in sel.LEVELS]


def seed_for(seed,cid):
    return int.from_bytes(hashlib.sha256(f'{seed}:{cid}'.encode()).digest()[:4],'little')


def draws(model,row,seed):
    return sel.posterior(model,row['features'],row['stops'],row['vehicles'],seed_for(seed,row['case_id']))


def fit_factor(model,rows,seed):
    # Independent calibration-side cases, not outer test observations.
    cal.require(len(rows)>=5 and len({r['case_id'] for r in rows})==len(rows), 'need unique dependence cases')
    cal.require(not set(model['train_ids']) & {r['case_id'] for r in rows}, 'dependence fit leakage')
    residual=[]
    for r in rows:
        obj,_,_=draws(model,r,seed)
        residual.append([np.mean([r['measurements'][str(u)][a]['unserved_count']-np.median(obj[a,u][:,0]) for u in sel.LEVELS])/r['stops'] for a in pf.ARMS])
    e=np.array(residual); centered=e-e.mean(0); norm=np.linalg.norm(centered,axis=0)
    z=np.divide(centered,norm,out=np.zeros_like(centered),where=norm>1e-12)
    corr=z.T@z; np.fill_diagonal(corr,1.)
    shrunk=(1-SHRINKAGE)*corr+SHRINKAGE*np.eye(len(pf.ARMS))
    eig,vec=np.linalg.eigh(shrunk)
    # Fixed positive shared difficulty factor; negative loadings allowed if supported.
    v=vec[:,-1]; v=v if v.sum()>=0 else -v
    load=np.clip(np.sqrt(max(0.,eig[-1]-1.))*v,-.95,.95) if np.any(norm>1e-12) else np.zeros(len(pf.ARMS))
    load=np.where(norm>1e-12,load,0.)
    return {'ids':[r['case_id'] for r in rows],'residual_correlation':corr.tolist(),'loadings':load.tolist(),'latent_correlation':(np.outer(load,load)+np.diag(1-load**2)).tolist(),'shrinkage':SHRINKAGE}


def couple(obj,factor,seed):
    """Permute entire arm trajectories; all within-arm joint draws are preserved."""
    rng=np.random.default_rng(seed); n=len(obj[KEYS[0]]); load=np.asarray(factor['loadings'])
    cal.require(load.shape==(len(pf.ARMS),) and np.isfinite(load).all() and np.all(np.abs(load)<1), 'invalid factor')
    latent=rng.normal(size=(n,1))*load+rng.normal(size=(n,len(load)))*np.sqrt(1-load**2)
    out={}
    for j,a in enumerate(pf.ARMS):
        score=np.mean([obj[a,u][:,0] for u in sel.LEVELS],axis=0)
        tie=rng.permutation(n); ranked=tie[np.argsort(score[tie],kind='stable')]
        perm=np.empty(n,dtype=int); perm[np.argsort(latent[:,j],kind='stable')]=ranked
        for u in sel.LEVELS:out[a,u]=obj[a,u][perm]
    return out


def score_joint(obj,row):
    # Exact empirical ensemble energy score; variogram p=1/2, equal pair weights.
    n=row['stops']; x=np.column_stack([obj[k][:,0] for k in KEYS])/n
    y=np.array([row['measurements'][str(u)][a]['unserved_count'] for a,u in KEYS])/n
    d=x.shape[1]; norm=np.sum(x*x,axis=1); pair=np.sqrt(np.maximum(norm[:,None]+norm[None,:]-2*x@x.T,0.))
    np.fill_diagonal(pair,0.)
    energy=(np.linalg.norm(x-y,axis=1).mean()-.5*pair.mean())/np.sqrt(d)
    i,j=np.triu_indices(d,1); delta=(np.abs(y[i]-y[j])**.5-np.mean(np.abs(x[:,i]-x[:,j])**.5,axis=0))**2
    cross=np.array([KEYS[a][0]!=KEYS[b][0] for a,b in zip(i,j)])
    q=np.quantile(x,[.05,.95],axis=0); hits=(q[0]<=y)&(y<=q[1])
    return {'energy':float(energy),'variogram':float(delta.mean()),'cross_arm_variogram':float(delta[cross].mean()),'covered':int(hits.sum()),'simultaneous':bool(hits.all()),'width':float((q[1]-q[0]).mean())}


def decision(model,row,obj,distance):
    # Exact v0.7.4 selection/safeguard logic; no change to thresholds or objectives.
    cap=model['cap']; opts=sel.allocations(cap); uniform=pf.allocation(cap); ui=opts.index(uniform)
    vals=np.stack([sel.best_draw(obj,c,cap//4) for c in opts]); wins=sel.less(vals[:,None],vals[None,:]); losses=sel.less(vals[None,:],vals[:,None]); score=(wins+.5*(~wins&~losses)).mean(axis=(1,2)); win=wins[:,ui].mean(1); loss=losses[:,ui].mean(1)
    i=max(range(len(opts)),key=lambda j:(score[j],sum(v>0 for v in opts[j].values()),-j))
    if distance>model['ood_threshold'] or row['features']['minimize_vehicles'] not in model['flags']: reason='out_of_distribution'; selected=ui
    elif i==ui or win[i]<sel.MIN_WIN or win[i]-loss[i]<sel.MIN_MARGIN: reason='insufficient_posterior_advantage'; selected=ui
    else: reason='posterior advantage'; selected=i
    def observed(c):return min(row['measurements'][str(c[a]//(cap//4))][a]['objective_vector'] for a in pf.ARMS if c[a])
    chosen=observed(opts[selected]); base=observed(uniform); oracle=min(observed(c) for c in opts)
    return {'selected_caps':opts[selected],'proposed_caps':opts[i],'reason':reason,'proposed_p_win':float(win[i]),'proposed_p_loss':float(loss[i]),'objective':chosen,'uniform_objective':base,'oracle35_objective':oracle,'vs_uniform':pf.outcome(base,chosen),'vs_oracle35':pf.outcome(oracle,chosen)}


def summarize(cases):
    out={}
    for key in ('independent','correlated'):
        v=[r[key] for r in cases]; s=[r['scores'] for r in v]
        out[key]={k:float(np.mean([r[k] for r in s])) for k in ('energy','variogram','cross_arm_variogram','width')}
        out[key].update(covered=sum(r['covered'] for r in s),observations=len(s)*len(KEYS),simultaneous_cases=sum(r['simultaneous'] for r in s),cases=len(s),vs_uniform=dict(Counter(r['decision']['vs_uniform'] for r in v)),vs_oracle35=dict(Counter(r['decision']['vs_oracle35'] for r in v)),nonuniform=sum(r['decision']['selected_caps']!=pf.allocation(cases[i]['cap']) for i,r in enumerate(v)))
    out['paired_correlated_vs_independent']=dict(Counter(pf.outcome(r['independent']['decision']['objective'],r['correlated']['decision']['objective']) for r in cases))
    return out


def experiment(rows,cap,seed=42):
    cal.validate_rows(rows,cap); ranked=cal.ordered(rows,f'v076-outer:{seed}'); cases=[]; folds=[]
    for i in range(cal.FOLDS):
        test=ranked[i::cal.FOLDS]; held={r['case_id'] for r in test}; pool=[r for r in ranked if r['case_id'] not in held]
        split=cal.ordered(pool,f'v076-inner:{seed}:{i}'); dep=split[:cal.CAL_SIZE]; fit=split[cal.CAL_SIZE:]; model=sel.fit(fit,cap); factor=fit_factor(model,dep,seed); measured=[]
        for r in test:
            obj,_,dist=draws(model,r,seed); joint=couple(obj,factor,seed_for(seed+1,r['case_id']))
            result={'case_id':r['case_id'],'fold':i,'cap':cap,'stops':r['stops']}
            for name,samples in [('independent',obj),('correlated',joint)]:result[name]={'scores':score_joint(samples,r),'decision':decision(model,r,samples,dist)}
            measured.append(result)
        cases.extend(measured); folds.append({'fold':i,'fit_ids':model['train_ids'],'test_ids':[r['case_id'] for r in test],'factor':factor,'metrics':summarize(measured)})
    final=cal.ordered(ranked,f'v076-final:{seed}'); model=sel.fit(final[cal.FINAL_CAL_SIZE:],cap); factor=fit_factor(model,final[:cal.FINAL_CAL_SIZE],seed)
    return {'version':VERSION,'seed':seed,'cap':cap,'metrics':summarize(cases),'folds':folds,'cases':cases,'final':{'model':model,'factor':factor},'limitations':['Selector-only cross-fitting; frozen neural rankers trained on all NA Train.','One regularized plug-in Gaussian factor, not full Bayesian factor inference.','Whole-arm rank coupling by mean unserved count; no fitted cross-objective covariance or guaranteed budget monotonicity.','Raw posterior marginals unchanged; v0.7.6 conformal intervals are not scenario draws.','Offline decisions from stored sweeps, no new search, no validation or EU evaluation.','Outer folds dependent; results descriptive.']}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('training_dir',type=Path); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    cal.require(not a.output.resolve().is_relative_to(a.training_dir.resolve()) and not a.output.exists(),'new output outside source run required')
    rows,cap,source=cal.load_training(a.training_dir); report=experiment(rows,cap,source['seed']); report['source']=source; report['implementation_sha256']=cal.sha(Path(__file__))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(f'Wrote {a.output}: {len(rows)} cases; {report["metrics"]}')


if __name__=='__main__':main()
