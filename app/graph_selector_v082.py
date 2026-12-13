"""v0.8.2: matched Bayesian head, allowing 6 or 16 graph latent features."""
import math
import numpy as np
from app import algorithm_selector as base, portfolio as pf
from app.graph_problem_features import GRAPH_FEATURES
from app.graph_encoder_v081 import LATENT_NAMES
from app.graph_encoder_v082 import names
WIDE_NAMES=names(16)
PROTOCOL=base.PROTOCOL
FEATURES=base.FEATURES
LEVELS=base.LEVELS
DRAWS=base.DRAWS
RHO=base.RHO
TARGETS=base.TARGETS
MIN_WIN=base.MIN_WIN
MIN_MARGIN=base.MIN_MARGIN
allocations=base.allocations
design=base.design
targets=base.targets
less=base.less
best_draw=base.best_draw

def fit(rows,cap,feature_names=FEATURES):
    allocations(cap)
    if tuple(feature_names) not in (FEATURES, FEATURES+GRAPH_FEATURES, FEATURES+LATENT_NAMES, FEATURES+WIDE_NAMES):raise ValueError('invalid feature set')
    if len(rows)<5 or len({r['case_id'] for r in rows})!=len(rows) or any(r['split']!='na_train' or r['status']!='VERIFIED' for r in rows):raise ValueError('need >=5 unique verified NA Train cases only')
    xx=np.array([[r['features'][f] for f in feature_names] for r in rows]);mean=xx.mean(0);sd=np.maximum(xx.std(0),.10);z=(xx-mean)/sd
    X=np.stack([design(t,u) for t in z for u in LEVELS]);d=X.shape[1]
    # Four correlated observations per case, independent case blocks. Fixed rho,
    # whiten with a Cholesky factor before conjugate normal-inverse-gamma fit.
    L=np.linalg.cholesky((1-RHO)*np.eye(4)+RHO*np.ones((4,4)))
    def whiten(a):return np.concatenate([np.linalg.solve(L,v) for v in np.split(a,len(rows))],axis=0)
    Xw=whiten(X);P=np.diag([.25]+[4.]*(d-1));post=P+Xw.T@Xw;V=np.linalg.inv(post)
    model={'protocol':PROTOCOL,'cap':cap,'feature_names':list(feature_names),'target_names':list(TARGETS),'mean':mean.tolist(),'scale':sd.tolist(),'train_z':z.tolist(),'train_ids':[r['case_id'] for r in rows],'flags':sorted(set(xx[:,list(feature_names).index('minimize_vehicles')].tolist())),'rho':RHO,'arms':{},'prior':{'precision_intercept':.25,'precision_slopes':4.,'alpha':3.,'beta':2.}}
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
    if model['protocol']!=PROTOCOL or tuple(model['feature_names']) not in (FEATURES, FEATURES+GRAPH_FEATURES, FEATURES+LATENT_NAMES, FEATURES+WIDE_NAMES):raise ValueError('incompatible selector')
    z=(np.array([x[f] for f in model['feature_names']])-model['mean'])/model['scale'];X=np.stack([design(z,u) for u in LEVELS]);rng=np.random.default_rng(seed)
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

