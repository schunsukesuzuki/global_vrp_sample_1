"""v0.8.5 Stage A: fit measured response surfaces with regime-conditioned graph residuals."""
import argparse
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from app import operator_scaling_v084 as prev, operator_experiment as ex
from app import graph_neural_operator_v083 as op, graph_encoder_v081 as enc
from app import graph_representation_experiment as v81, graph_feature_experiment as v80
from app import dataset_expansion as de, expanded_benchmark as eb

VERSION='0.8.5'
TYPES=('cvrp','cvrptw','vrp','vrptw','tsp')
CONDITIONS={'P':'pooled_scalar_ridge','Q':'regime_scalar_ridge','R':'regime_random_graph_residual','S':'regime_learned_graph_residual'}
RIDGE=.01
STEPS=400
LR=.005
L2=.01
FLOORS=np.array([.025,.025,.1,.1])
require=de.require

def categories(rows):
    types=[r['raw_type'] for r in rows]
    require(all(t in TYPES for t in types),'unknown problem regime')
    return np.array([[float(t==k) for k in TYPES] for t in types])

def design(s,c,levels,regime):
    b=ex.budget(levels);q=op.budget_features(b)
    n=len(s);k=len(b)
    x=np.broadcast_to(s[:,None,:],(n,k,s.shape[1]))
    l=np.broadcast_to(q[None,:,:],(n,k,2))
    blocks=[np.ones((n,k,1)),x,l,l[:,:,:1]*x[:,:,2:4]]
    if regime:
        z=np.broadcast_to(c[:,None,:],(n,k,c.shape[1]))
        blocks.extend([z,z*l[:,:,:1],z*l[:,:,1:2]])
    return np.concatenate(blocks,axis=2)

def ridge(x,y,w,penalty=RIDGE):
    # x: case/query/design, y: case/arm/query/target.
    # Match the data term mean over cases (group weighted), arms, queries, targets.
    n,q,d=x.shape
    require(y.shape==(n,4,q,4) and len(w)==n,'ridge shape mismatch')
    a=x.reshape(n*q,d);v=y.transpose(0,2,1,3).reshape(n*q,16)
    wq=np.repeat(w/q,q)
    p=np.eye(d)*penalty;p[0,0]=0
    coef=np.linalg.solve(a.T@(wq[:,None]*a)+p,a.T@(wq[:,None]*v))
    require(np.isfinite(coef).all(),'nonfinite ridge')
    return coef.reshape(d,4,4).transpose(1,0,2)

def predict_head(x,h):
    return np.einsum('nqd,adt->naqt',x,h)

def residual_design(p,graphs,levels):
    z=np.stack([op.forward(p,g,ex.budget(levels))[0] for g in graphs])
    return np.concatenate([np.ones((*z.shape[:2],1)),z],axis=2)

def residual_loss_grad(p,graphs,y,w,levels):
    """Graph-only residual: scalar baseline is frozen, no scalar bypass."""
    grad={k:np.zeros_like(v) for k,v in p.items()};data=0.
    b=ex.budget(levels)
    for g,t,weight in zip(graphs,y,w):
        z,(x,out,inc,h,a,q,v)=op.forward(p,g,b)
        err=np.einsum('qd,adt->aqt',z,p['head'])+p['bias'][:,None,:]-t
        data+=weight*float(np.mean(err**2))
        dy=2*weight*err/err.size
        grad['head']+=np.einsum('qd,aqt->adt',z,dy)
        grad['bias']+=dy.sum(1)
        dz=np.einsum('adt,aqt->qd',p['head'],dy)
        dv=(1-v*v)*dz[:,None,:]/v.shape[1]
        grad['w2']+=a.T@dv.sum(0);grad['q']+=q.T@dv.sum(1);grad['b2']+=dv.sum((0,1))
        da=dv.sum(0)@p['w2'].T
        d0,d1,d2=np.split(da,3,axis=1)
        dh=(d0+out.T@d1+inc.T@d2)*(1-h*h)
        grad['w1']+=x.T@dh;grad['b1']+=dh.sum(0)
    loss=data
    for k in ('w1','w2','q'):
        loss+=L2*float(np.sum(p[k]**2))
        grad[k]+=2*L2*p[k]
    # Ridge penalty scaled by 16 outputs, consistent with ridge() above.
    loss+=RIDGE/16*float(np.sum(p['head']**2))
    grad['head']+=2*RIDGE/16*p['head']
    return loss,grad,data

def fit_residual(gs,y,w,levels,seed,steps=STEPS):
    p=op.init(seed)
    h=ridge(residual_design(p,gs,levels),y,w)
    p['head']=h[:,1:,:].copy();p['bias']=h[:,0,:].copy()
    random={k:v.copy() for k,v in p.items()}
    m={k:np.zeros_like(v) for k,v in p.items()};v={k:np.zeros_like(x) for k,x in p.items()}
    history=[]
    for i in range(1,steps+1):
        loss,g,data=residual_loss_grad(p,gs,y,w,levels)
        require(np.isfinite(loss) and all(np.isfinite(x).all() for x in g.values()),'nonfinite residual fit')
        if i==1 or (i-1)%50==0:history.append({'step':i-1,'loss':loss,'data_mse':data})
        for k in p:
            m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
            p[k]-=LR*(m[k]/(1-.9**i))/(np.sqrt(v[k]/(1-.999**i))+1e-8)
    loss,_,data=residual_loss_grad(p,gs,y,w,levels)
    require(np.isfinite(loss),'nonfinite final residual loss')
    history.append({'step':steps,'loss':loss,'data_mse':data})
    # Both random and learned kernels get the identical optimal ridge readout.
    rh=ridge(residual_design(random,gs,levels),y,w)
    lh=ridge(residual_design(p,gs,levels),y,w)
    return {'random':random,'learned':p,'random_head':rh,'learned_head':lh,'history':history}

def fit(rows,graphs,levels,seed,steps=STEPS):
    require(len(rows)>1 and all(r['v3_role'] in ('v2_train','new_train') for r in rows),'fit roles only')
    x=np.array([ex.scalar(r) for r in rows]);c=categories(rows)
    y=np.array([ex.target(r,levels) for r in rows])
    w=op.weights([r['group_id'] for r in rows])
    require(np.isclose(w.sum(),1.) and np.isfinite(y).all(),'invalid fit values')
    norm=op.normalize(graphs,x,y,[r['group_id'] for r in rows])
    s=(x-norm['scalar_mean'])/norm['scalar_scale']
    yn=(y-norm['target_mean'][None,:,None,:])/norm['target_scale'][None,:,None,:]
    xp=design(s,c,levels,False);xq=design(s,c,levels,True)
    ph=ridge(xp,yn,w);qh=ridge(xq,yn,w)
    residual=yn-predict_head(xq,qh)
    gs=[enc.prepare(g,norm['mean'],norm['scale']) for g in graphs]
    state=fit_residual(gs,residual,w,levels,seed,steps)
    state.update(normalization=norm,pooled_head=ph,regime_head=qh,
                 target_spectra=prev.target_spectra(rows,levels),
                 residual_spectra={'unserved':prev.spectrum(residual[:,:,:,0].reshape(len(rows),-1),True),
                                   'four_targets':prev.spectrum(residual.reshape(len(rows),-1),True)})
    return state

def predict(state,rows,graphs,levels):
    n=state['normalization'];x=np.array([ex.scalar(r) for r in rows]);s=(x-n['scalar_mean'])/n['scalar_scale'];c=categories(rows)
    p=predict_head(design(s,c,levels,False),state['pooled_head'])
    q=predict_head(design(s,c,levels,True),state['regime_head'])
    gs=[enc.prepare(g,n['mean'],n['scale']) for g in graphs]
    r=q+predict_head(residual_design(state['random'],gs,levels),state['random_head'])
    t=q+predict_head(residual_design(state['learned'],gs,levels),state['learned_head'])
    out={k:v*n['target_scale'][None,:,None,:]+n['target_mean'][None,:,None,:] for k,v in zip(CONDITIONS,(p,q,r,t))}
    require(all(np.isfinite(a).all() for a in out.values()),'nonfinite prediction')
    return out

def evaluate(state,rows,graphs,levels):
    ys=np.array([ex.target(r,levels) for r in rows]);pred=predict(state,rows,graphs,levels)
    result={}
    for label,ps in pred.items():
        records=[]
        for r,y,p in zip(rows,ys,ps):
            # Raw transformed-target fit error and bounded unserved-count error are separate.
            z=(p-y)/state['normalization']['target_scale'][:,None,:]
            est=np.rint(np.clip(p[:,:,0],0,1)*r['stops'])
            actual=np.rint(y[:,:,0]*r['stops'])
            records.append({'case_id':r['case_id'],'group_id':r['group_id'],'raw_type':r['raw_type'],
                            'normalized_mae':float(np.mean(np.abs(est-actual))/r['stops']),
                            'raw_target_mae':np.abs(p-y).mean((0,1)).tolist(),
                            'standardized_mse':float(np.mean(z*z)),
                            'prediction':p.tolist(),'target':y.tolist()})
        result[label]=records
    return result

def metrics(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['group_id']].append(r)
    avg=lambda key: np.mean([np.mean([r[key] for r in rs],axis=0) for rs in groups.values()],axis=0)
    return {'cases':len(rows),'groups':len(groups),'group_mean_mae':float(avg('normalized_mae')),
            'group_raw_target_mae':avg('raw_target_mae').tolist(),'group_standardized_mse':float(avg('standardized_mse'))}

def summary(rows):
    return {'metrics':metrics(rows),'by_regime':{t:metrics([r for r in rows if r['raw_type']==t]) for t in TYPES if any(r['raw_type']==t for r in rows)},'cases':rows}

def latent(state,rows,graphs,levels):
    n=state['normalization'];gs=[enc.prepare(g,n['mean'],n['scale']) for g in graphs]
    out={}
    for k,p in [('R',state['random']),('S',state['learned'])]:
        z=residual_design(p,gs,levels)[:,:,1:]
        out[k]={'case_ids':[r['case_id'] for r in rows],'levels':list(levels),'fields':z.tolist(),
                'per_query':{str(u):prev.spectrum(z[:,j,:]) for j,u in enumerate(levels)}}
    return out

def run(rows,graphs,plan):
    by={r['case_id']:r for r in rows};ev=prev.validate_plan(plan,by)
    out={};evidence=[]
    for mode,(train_levels,test_levels) in prev.MODES.items():
        old={k:[] for k in CONDITIONS};new={k:[] for k in CONDITIONS};fits={k:[] for k in CONDITIONS}
        for f in plan['folds']:
            fold=f['fold'];fit_ids=f['nested_fit_ids']['all_new_groups']
            part={'fit':[by[c] for c in fit_ids],'old_test':[by[c] for c in f['test_ids']],'new_evaluation':[by[c] for c in ev]}
            gs={k:[graphs[r['case_id']] for r in rs] for k,rs in part.items()}
            print('Fold',fold,mode,'fit',len(fit_ids),flush=True)
            st=fit(part['fit'],gs['fit'],train_levels,42+fold)
            results={k:evaluate(st,rs,gs[k],train_levels if k=='fit' else test_levels) for k,rs in part.items()}
            for label in CONDITIONS:
                fits[label].append(summary(results['fit'][label]))
                old[label].extend(r|{'fold':fold} for r in results['old_test'][label])
                new[label].append(summary(results['new_evaluation'][label]))
            evidence.append({'fold':fold,'mode':mode,'fit_ids':fit_ids,'test_ids':f['test_ids'],'evaluation_ids':ev,
                             'train_levels':list(train_levels),'test_levels':list(test_levels),
                             'state':v81.serial(st),'latent':{k:latent(st,rs,gs[k],train_levels if k=='fit' else test_levels) for k,rs in part.items()}})
        conditions={}
        old_ids={r['case_id'] for r in rows if r['v3_role']=='v2_train'}
        for k in CONDITIONS:
            require(len(old[k])==len(old_ids)==len({r['case_id'] for r in old[k]}) and {r['case_id'] for r in old[k]}==old_ids,'old OOF mismatch')
            require(len(new[k])==5 and all(len(q['cases'])==len(ev) and {r['case_id'] for r in q['cases']}==set(ev) for q in new[k]),'new evaluation mismatch')
            conditions[k]={'fit_by_fold':fits[k],'old_oof':summary(old[k]),'new_evaluation_by_fold':new[k],
                           'fit_mean_mae':float(np.mean([q['metrics']['group_mean_mae'] for q in fits[k]])),
                           'new_mean_mae':float(np.mean([q['metrics']['group_mean_mae'] for q in new[k]]))}
        contrasts={}
        for a,b in [('Q','P'),('R','Q'),('S','R'),('S','Q')]:
            x,y=conditions[a],conditions[b]
            paired=[prev.compare(i['cases'],j['cases']) for i,j in zip(x['new_evaluation_by_fold'],y['new_evaluation_by_fold'])]
            contrasts[a+'_minus_'+b]={'old_oof':prev.compare(x['old_oof']['cases'],y['old_oof']['cases']),
                                    'new_by_fold':paired,'new_mean_delta':float(np.mean([q['group_mean_delta'] for q in paired])),
                                    'fit_mean_delta':x['fit_mean_mae']-y['fit_mean_mae']}
        out[mode]={'conditions':conditions,'contrasts':contrasts}
    return {'version':VERSION,'stage':'A_point_fit','results':out,'fit_evidence':evidence,
            'limitations':['Fixed all-new fit cohorts; no new routing, ranker training, Bayesian uncertainty or allocation claims.',
                           'Fit residuals are in-sample from a frozen ridge baseline; no held targets used. Fit error is not generalization.',
                           'New evaluation previously exposed, repeated under five models; old folds selector-level only.',
                           'Single base seed; raw type is known input metadata, not inferred from outcomes. Rare regimes have limited support.',
                           'Raw latent spectra and standardized residual spectra are differently scaled; higher PR is not itself success.']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('artifacts'))
    for k in ('training-dir','profile','v2-sweep','v3-sweep','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--check-only',action='store_true');a=p.parse_args()
    v80.new_output(a.output,a.root,a.training_dir,a.profile)
    require(not any(a.output.resolve().is_relative_to(d.resolve()) for d in (a.v2_sweep,a.v3_sweep)),'output overlaps sweep')
    rows,graphs,v3,paths=prev.inputs(a.root,a.training_dir,a.profile,a.v2_sweep,a.v3_sweep)
    categories(rows)
    print('Input gate PASS: 210 cases, 3360 observations',flush=True)
    if a.check_only:return
    report=run(rows,graphs,v3['plan'])
    require(all(de.sha(p)==prev.PIN[k] for k,p in paths.items()),'input drift')
    repo=Path(__file__).resolve().parent.parent
    mods=(prev,ex,op,enc,v81,v80,de,eb)
    report['implementation_sha256']={str(p.relative_to(repo)):de.sha(p) for p in [Path(__file__).resolve()]+[Path(m.__file__).resolve() for m in mods]}
    report['source']=prev.PIN|{'v3_self':v3['manifest_sha256_self']}
    report['protocol']={'conditions':CONDITIONS,'types':list(TYPES),'size':'all_new_groups','steps':STEPS,'lr':LR,'ridge':RIDGE,'l2':L2,'seed':42,'numpy':np.__version__}
    a.output.parent.mkdir(parents=True,exist_ok=True);eb.write_new(a.output,report)
    for mode,d in report['results'].items():
        print(mode,{k:{'fit':q['fit_mean_mae'],'old':q['old_oof']['metrics']['group_mean_mae'],'new':q['new_mean_mae']} for k,q in d['conditions'].items()},flush=True)
    print('Wrote',a.output,'SHA256:',de.sha(a.output),flush=True)

if __name__=='__main__':main()
