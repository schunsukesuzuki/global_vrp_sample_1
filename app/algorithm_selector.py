"""v0.7.4: train-only, problem-aware Bayesian budget allocation.
No neural retraining. Exact conjugate regression conditional on fixed covariance
assumptions; posterior predictive scenario decision, not an optimality proof.
"""
import itertools, math
import numpy as np
from app import portfolio as pf

PROTOCOL='bayesian-portfolio-v1'
LEVELS=(1,2,3,4)
DRAWS=1024
RHO=.75
FEATURES=('log_visits','log_vehicles','log_visits_per_vehicle','log_capacity_pressure','capacity_heterogeneity','static_capacity_eligibility','window_fraction','log_window_width_hours','log_mean_sample_travel_seconds','minimize_vehicles')
TARGETS=('unserved_fraction','used_vehicle_fraction','log_travel_per_visit','log_runtime_seconds')
MIN_WIN=.55
MIN_MARGIN=.10

def features(p,ds,cs):
    n,k=len(ds),len(cs)
    dims=sorted({d for c in cs for d in c})
    pressure=[];hetero=[]
    for d in dims:
        cap=np.array([c.get(d,0) for c in cs],float); demand=sum(x.get(d,0) for x in ds)
        pressure.append(min(100.,float(demand)/max(float(cap.sum()),1e-9)))
        hetero.append(float(cap.std()/max(float(cap.mean()),1e-9)))
    idx=np.linspace(0,n-1,min(n,128),dtype=int)
    eligible=np.mean([sum(all(ds[i].get(d,0)<=v for d,v in c.items()) for c in cs)/k for i in idx])
    windows=[v.get('time_windows') or [] for v in p['visits']]
    finite=[w['end']-w['start'] for ws in windows for w in ws if w.get('start') is not None and w.get('end') is not None]
    loc=[p['visits'][i]['location'] for i in idx];m=p['travel_seconds']
    distances=[m[a][b] for a,b in zip(loc,loc[1:])]
    x=[math.log1p(n),math.log1p(k),math.log1p(n/k),math.log1p(max(pressure,default=0)),max(hetero,default=0),float(eligible),sum(bool(w) for w in windows)/n,math.log1p(float(np.median(finite))/3600) if finite else 0.,math.log1p(float(np.mean(distances))) if distances else 0.,float(p['source_objective']['minimize_vehicles'])]
    if not np.isfinite(x).all():raise ValueError('nonfinite features')
    return dict(zip(FEATURES,x))

def allocations(cap):
    if type(cap) is not int or cap<100 or cap%4:raise ValueError('selector cap must be integer >=100 and divisible by four')
    return [dict(zip(pf.ARMS,(u*(cap//4) for u in units))) for units in itertools.product(range(5),repeat=4) if sum(units)==4]

def design(z,units):
    b=math.log(units/4.)
    return np.r_[1.,z,b,b*z[2],b*z[3]]

def targets(row,metrics):
    return [metrics['unserved_count']/row['stops'],metrics['used_vehicle_count']/row['vehicles'],math.log1p(metrics['total_travel_seconds']/row['stops']),math.log1p(metrics['algorithm_seconds'])]

def fit(rows,cap):
    allocations(cap)
    if len(rows)<5 or len({r['case_id'] for r in rows})!=len(rows) or any(r['split']!='na_train' or r['status']!='VERIFIED' for r in rows):raise ValueError('need >=5 unique verified NA Train cases only')
    xx=np.array([[r['features'][f] for f in FEATURES] for r in rows]);mean=xx.mean(0);sd=np.maximum(xx.std(0),.10);z=(xx-mean)/sd
    X=np.stack([design(t,u) for t in z for u in LEVELS]);d=X.shape[1]
    # Four correlated observations per case, independent case blocks. Fixed rho,
    # whiten with a Cholesky factor before conjugate normal-inverse-gamma fit.
    L=np.linalg.cholesky((1-RHO)*np.eye(4)+RHO*np.ones((4,4)))
    def whiten(a):return np.concatenate([np.linalg.solve(L,v) for v in np.split(a,len(rows))],axis=0)
    Xw=whiten(X);P=np.diag([.25]+[4.]*(d-1));post=P+Xw.T@Xw;V=np.linalg.inv(post)
    model={'protocol':PROTOCOL,'cap':cap,'feature_names':list(FEATURES),'target_names':list(TARGETS),'mean':mean.tolist(),'scale':sd.tolist(),'train_z':z.tolist(),'train_ids':[r['case_id'] for r in rows],'flags':sorted(set(xx[:,-1].tolist())),'rho':RHO,'arms':{},'prior':{'precision_intercept':.25,'precision_slopes':4.,'alpha':3.,'beta':2.}}
    nearest=np.sqrt(((z[:,None]-z[None,:])**2).mean(2));np.fill_diagonal(nearest,np.inf)
    model['ood_threshold']=max(1.,float(np.quantile(nearest.min(1),.95))*1.5)
    for a in pf.ARMS:
        ys=[]
        for r in rows:
            for u in LEVELS:
                met=r['measurements'][str(u)][a]
                if met['stop_reason']=='safety_timeout' or not 0<=met['evaluations']<=cap*u//4:raise ValueError('invalid sweep measurement')
                ys.append(targets(r,met))
        y=np.array(ys);ym=y.mean(0);ysd=np.maximum(y.std(0),[.025,.025,.1,.1]);yw=whiten((y-ym)/ysd);m=V@Xw.T@yw
        beta=2.+.5*np.sum((yw-Xw@m)**2,axis=0)+.5*np.sum(m*(P@m),axis=0)
        model['arms'][a]={'center':ym.tolist(),'scale':ysd.tolist(),'coef':m.tolist(),'cov':V.tolist(),'alpha':3.+len(y)/2,'beta':beta.tolist()}
    return model

def posterior(model,x,n,k,seed):
    if model['protocol']!=PROTOCOL or model['feature_names']!=list(FEATURES):raise ValueError('incompatible selector')
    z=(np.array([x[f] for f in FEATURES])-model['mean'])/model['scale'];X=np.stack([design(z,u) for u in LEVELS]);rng=np.random.default_rng(seed)
    obj={};intervals={};flag=bool(x['minimize_vehicles'])
    for a in pf.ARMS:
        m=model['arms'][a];sig2=1/rng.gamma(m['alpha'],1/np.array(m['beta']),size=(DRAWS,4));sig=np.sqrt(sig2)
        coef=np.array(m['coef'])[None,:,:]+(np.linalg.cholesky(m['cov'])@rng.normal(size=(DRAWS,X.shape[1],4)))*sig[:,None,:]
        noise=(math.sqrt(RHO)*rng.normal(size=(DRAWS,1,4))+math.sqrt(1-RHO)*rng.normal(size=(DRAWS,4,4)))*sig[:,None,:]
        y=(X@coef+noise)*m['scale']+m['center'];v=np.stack([np.rint(np.clip(y[:,:,0],0,1)*n),np.rint(np.clip(y[:,:,1],0,1)*k),np.rint(np.expm1(np.clip(y[:,:,2],0,25))*n)],axis=-1)
        # Structural bounds only; predictions are not independently verified solutions.
        v[:,:,1]=np.minimum(v[:,:,1],n-v[:,:,0]);v[:,:,1]=np.where(v[:,:,0]<n,np.maximum(v[:,:,1],1),0);v[:,:,2]=np.where(v[:,:,0]==n,0,v[:,:,2]);time=np.expm1(np.clip(y[:,:,3],0,25))
        for u in LEVELS:
            q=v[:,u-1,:][:,[0,1,2] if flag else [0,2]];obj[a,u]=q
            intervals[f'{a}:{u}']={'objective_quantiles_05_50_95':np.quantile(q,[.05,.5,.95],axis=0).tolist(),'runtime_seconds_quantiles_05_50_95':np.quantile(time[:,u-1],[.05,.5,.95]).tolist()}
    distance=float(np.sqrt(((np.array(model['train_z'])-z)**2).mean(1)).min())
    return obj,intervals,distance

def less(a,b):
    eq=np.ones(np.broadcast_shapes(a.shape[:-1],b.shape[:-1]),dtype=bool);lt=np.zeros_like(eq)
    for i in range(a.shape[-1]):
        lt|=eq&(a[...,i]<b[...,i]);eq&=a[...,i]==b[...,i]
    return lt

def best_draw(obj,caps,unit):
    values=[obj[a,caps[a]//unit] for a in pf.ARMS if caps[a]];best=values[0].copy()
    for v in values[1:]:best=np.where(less(v,best)[:,None],v,best)
    return best

def choose(model,x,n,k,seed):
    cap=model['cap'];opts=allocations(cap);uniform=pf.allocation(cap);obj,intervals,distance=posterior(model,x,n,k,seed)
    vals=np.stack([best_draw(obj,c,cap//4) for c in opts]);ui=opts.index(uniform);wins=less(vals[:,None],vals[None,:]);losses=less(vals[None,:],vals[:,None]);score=(wins+.5*(~wins&~losses)).mean(axis=(1,2));win=wins[:,ui].mean(1);loss=losses[:,ui].mean(1)
    # Tie preference for the more diverse allocation then fixed enumeration order.
    i=max(range(len(opts)),key=lambda j:(score[j],sum(v>0 for v in opts[j].values()),-j))
    reason='posterior advantage'
    if distance>model['ood_threshold'] or x['minimize_vehicles'] not in model['flags']:reason='out_of_distribution';selected=ui
    elif i==ui or win[i]<MIN_WIN or win[i]-loss[i]<MIN_MARGIN:reason='insufficient_posterior_advantage';selected=ui
    else:selected=i
    return {'protocol':PROTOCOL,'selected_caps':opts[selected],'proposed_caps':opts[i],'uniform_caps':uniform,'reason':reason,'ood_distance':distance,'ood_threshold':model['ood_threshold'],'draws':DRAWS,'seed':seed,'p_win_vs_uniform':float(win[selected]),'p_loss_vs_uniform':float(loss[selected]),'proposed_p_win':float(win[i]),'proposed_p_loss':float(loss[i]),'alternatives':[{'caps':c,'mean_pairwise_lex_score':float(score[j]),'p_win_vs_uniform':float(win[j]),'p_loss_vs_uniform':float(loss[j])} for j,c in enumerate(opts)],'posterior_predictions':intervals,'note':'Model-based posterior scenarios, conditional on assumed covariance and independent arm/metric regressions; not calibrated guarantees. Objective B used exactly for observed solutions.'}

def grouped_diagnostics(rows,cap,seed):
    """Five case-group folds on train only; no thresholds tuned from this report.
    NNs remain frozen and in-sample on every train fold. Not neural OOF.
    """
    rng=np.random.default_rng(seed);order=rng.permutation(len(rows));folds=np.array_split(order,min(5,len(rows)));out=[]
    if len(rows)<7:return {'note':'Not enough cases for grouped selector diagnostic'}
    for j,hold in enumerate(folds):
        keep=[r for i,r in enumerate(rows) if i not in set(hold.tolist())];model=fit(keep,cap)
        for i in hold:
            r=rows[int(i)];d=choose(model,r['features'],r['stops'],r['vehicles'],seed+int(i)+1)
            def observed(caps):return min(r['measurements'][str(caps[a]//(cap//4))][a]['objective_vector'] for a in pf.ARMS if caps[a])
            a,b=observed(d['selected_caps']),observed(d['uniform_caps']);cover=[]
            for arm in pf.ARMS:
                for u in LEVELS:
                    q=d['posterior_predictions'][f'{arm}:{u}']['objective_quantiles_05_50_95'];y=r['measurements'][str(u)][arm]['objective_vector'];cover.extend(lo<=v<=hi for lo,v,hi in zip(q[0],y,q[2]))
            out.append({'case_id':r['case_id'],'fold':j,'fit_ids':model['train_ids'],'reason':d['reason'],'selected_caps':d['selected_caps'],'adaptive_vector':a,'uniform_vector':b,'outcome':pf.outcome(b,a),'interval_covered':sum(cover),'interval_count':len(cover)})
    from collections import Counter
    return {'folds':len(folds),'cases':len(out),'adaptive_vs_uniform':dict(Counter(r['outcome'] for r in out)),'marginal_90pct_interval_empirical_coverage':sum(r['interval_covered'] for r in out)/sum(r['interval_count'] for r in out),'rows':out,'note':'Grouped cross-validation of selector only; uses stored NA Train sweep results, with frozen NNs trained on all NA Train. Not independent neural evaluation. No tuning based on this diagnostic.'}
