"""v0.8.5 A.1: matched loss/FiLM ablation with fit-internal checkpoint selection."""
import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
from app import regime_residual_v085 as base, operator_scaling_v084 as prev
from app import operator_experiment as ex, graph_neural_operator_v083 as op
from app import graph_encoder_v081 as enc, graph_representation_experiment as v81
from app import graph_feature_experiment as v80, dataset_expansion as de, expanded_benchmark as eb

VERSION='0.8.5'
VARIANTS={'S':('mse',False,False),'T':('mse',True,False),'U':('huber',True,False),
          'V':('mse',False,True),'W':('huber',True,True)}
STEPS=400
CHECKPOINTS=tuple(range(0,STEPS+1,25))
DELTA=1.
require=de.require

def weights(weighted):
    return np.array([4.,1.,1.,1.])*4/7 if weighted else np.ones(4)

def loss_terms(err,kind):
    if kind=='mse':return err**2,2*err
    if kind=='huber':
        a=np.abs(err)
        return np.where(a<=DELTA,err**2,2*DELTA*a-DELTA**2),2*np.clip(err,-DELTA,DELTA)
    raise ValueError('unknown loss')

def split_inner(rows,fold):
    """Deterministic 20% group split, stratified by group regime signature."""
    members=defaultdict(list)
    for r in rows:
        require(r['v3_role'] in ('v2_train','new_train'),'fit roles only')
        members[r['group_id']].append(r)
    strata=defaultdict(list)
    for g,rs in members.items():strata[tuple(sorted({r['raw_type'] for r in rs}))].append(g)
    held=set()
    for ids in strata.values():
        ids=sorted(ids,key=lambda g:hashlib.sha256(f'085a1:{fold}:{g}'.encode()).hexdigest())
        if len(ids)>1:held.update(ids[:min(len(ids)-1,max(1,len(ids)//5))])
    train=[i for i,r in enumerate(rows) if r['group_id'] not in held]
    val=[i for i,r in enumerate(rows) if r['group_id'] in held]
    require(train and val and not ({rows[i]['group_id'] for i in train}&{rows[i]['group_id'] for i in val}),'invalid inner split')
    return train,val

def forward(p,g,c,levels):
    x,out,inc=g;q=op.budget_features(ex.budget(levels))
    h=np.tanh(x@p['w1']+p['b1'])
    a=np.concatenate([h,out@h,inc@h],axis=1)
    u=a@p['w2']
    gamma=1+c@p['film_gamma'] if 'film_gamma' in p else np.ones(op.WIDTH)
    beta=c@p['film_beta'] if 'film_beta' in p else np.zeros(op.WIDTH)
    v=np.tanh((u*gamma+beta)[None,:,:]+(q@p['q'])[:,None,:]+p['b2'])
    return v.mean(1),(x,out,inc,h,a,q,u,gamma,v)

def design(p,gs,cs,levels):
    z=np.stack([forward(p,g,c,levels)[0] for g,c in zip(gs,cs)])
    return np.concatenate([np.ones((*z.shape[:2],1)),z],axis=2)

def head_fit(x,y,w,kind,alpha):
    """Same penalized objective as encoder readout; Huber IRLS, intercept free."""
    if kind=='mse' and np.all(alpha==1):return base.ridge(x,y,w)
    n,q,d=x.shape;a=x.reshape(n*q,d)
    v=y.transpose(0,2,1,3).reshape(n*q,16)
    wq=np.repeat(w/q,q)
    reg=np.eye(d)*base.RIDGE;reg[0,0]=0
    initial=base.ridge(x,y,w).transpose(1,0,2).reshape(d,16)
    coef=initial.copy()
    for j in range(16):
        z=coef[:,j];lam=reg/alpha[j%4]
        for _ in range(50 if kind=='huber' else 1):
            e=a@z-v[:,j]
            robust=np.minimum(1.,DELTA/np.maximum(np.abs(e),1e-12)) if kind=='huber' else np.ones_like(e)
            ww=wq*robust
            new=np.linalg.solve(a.T@(ww[:,None]*a)+lam,a.T@(ww*v[:,j]))
            change=np.max(np.abs(new-z));z=new
            if change<1e-9:break
        coef[:,j]=z
    require(np.isfinite(coef).all(),'nonfinite residual head')
    return coef.reshape(d,4,4).transpose(1,0,2)

def loss_grad(p,gs,cs,y,w,levels,kind,alpha):
    grad={k:np.zeros_like(v) for k,v in p.items()};data=0.
    for g,c,t,weight in zip(gs,cs,y,w):
        z,(x,out,inc,h,a,q,u,gamma,v)=forward(p,g,c,levels)
        err=np.einsum('qd,adt->aqt',z,p['head'])+p['bias'][:,None,:]-t
        value,deriv=loss_terms(err,kind)
        data+=weight*float(np.mean(value*alpha))
        dy=weight*deriv*alpha/err.size
        grad['head']+=np.einsum('qd,aqt->adt',z,dy)
        grad['bias']+=dy.sum(1)
        dz=np.einsum('adt,aqt->qd',p['head'],dy)
        dv=(1-v*v)*dz[:,None,:]/v.shape[1]
        dvn=dv.sum(0)
        if 'film_gamma' in p:
            grad['film_gamma']+=np.outer(c,(dvn*u).sum(0))
            grad['film_beta']+=np.outer(c,dvn.sum(0))
        du=dvn*gamma
        grad['w2']+=a.T@du;grad['q']+=q.T@dv.sum(1);grad['b2']+=dv.sum((0,1))
        da=du@p['w2'].T;d0,d1,d2=np.split(da,3,axis=1)
        dh=(d0+out.T@d1+inc.T@d2)*(1-h*h)
        grad['w1']+=x.T@dh;grad['b1']+=dh.sum(0)
    loss=data
    for k in ('w1','w2','q','film_gamma','film_beta'):
        if k in p:
            loss+=base.L2*float(np.sum(p[k]**2));grad[k]+=2*base.L2*p[k]
    loss+=base.RIDGE/16*float(np.sum(p['head']**2));grad['head']+=2*base.RIDGE/16*p['head']
    require(np.isfinite(loss) and all(np.isfinite(v).all() for v in grad.values()),'nonfinite training')
    return loss,grad,data

def prepare(rows,graphs,levels):
    require(len(rows)>1 and all(r['v3_role'] in ('v2_train','new_train') for r in rows),'fit roles only')
    x=np.array([ex.scalar(r) for r in rows]);cs=base.categories(rows)
    y=np.array([ex.target(r,levels) for r in rows])
    groups=[r['group_id'] for r in rows];w=op.weights(groups)
    norm=op.normalize(graphs,x,y,groups)
    s=(x-norm['scalar_mean'])/norm['scalar_scale']
    yn=(y-norm['target_mean'][None,:,None,:])/norm['target_scale'][None,:,None,:]
    qh=base.ridge(base.design(s,cs,levels,True),yn,w)
    residual=yn-base.predict_head(base.design(s,cs,levels,True),qh)
    gs=[enc.prepare(g,norm['mean'],norm['scale']) for g in graphs]
    return {'norm':norm,'qh':qh,'gs':gs,'cs':cs,'y':residual,'w':w}

def checkpoint(p,d,levels,kind,alpha):
    h=head_fit(design(p,d['gs'],d['cs'],levels),d['y'],d['w'],kind,alpha)
    return {'normalization':d['norm'],'regime_head':d['qh'],'kernel':{k:v.copy() for k,v in p.items()},'head':h}

def predict(st,rows,graphs,levels):
    n=st['normalization'];x=np.array([ex.scalar(r) for r in rows]);cs=base.categories(rows)
    s=(x-n['scalar_mean'])/n['scalar_scale']
    q=base.predict_head(base.design(s,cs,levels,True),st['regime_head'])
    gs=[enc.prepare(g,n['mean'],n['scale']) for g in graphs]
    z=design(st['kernel'],gs,cs,levels)
    y=(q+base.predict_head(z,st['head']))*n['target_scale'][None,:,None,:]+n['target_mean'][None,:,None,:]
    require(np.isfinite(y).all(),'nonfinite prediction')
    return y,z[:,:,1:]

def evaluate(st,rows,graphs,levels,save=True):
    pred,z=predict(st,rows,graphs,levels)
    ys=np.array([ex.target(r,levels) for r in rows])
    records=[]
    for r,y,p in zip(rows,ys,pred):
        e=(p-y)/st['normalization']['target_scale'][:,None,:]
        est=np.rint(np.clip(p[:,:,0],0,1)*r['stops']);actual=np.rint(y[:,:,0]*r['stops'])
        record={'case_id':r['case_id'],'group_id':r['group_id'],'raw_type':r['raw_type'],
                'normalized_mae':float(np.mean(np.abs(est-actual))/r['stops']),
                'raw_target_mae':np.abs(p-y).mean((0,1)).tolist(),'standardized_mse':float(np.mean(e*e))}
        if save:record.update(prediction=p.tolist(),target=y.tolist())
        records.append(record)
    return records,z

def train(d,levels,seed,variant,checkpoints,observer=None):
    kind,weighted,film=VARIANTS[variant];alpha=weights(weighted)
    p=op.init(seed)
    if film:p.update(film_gamma=np.zeros((len(base.TYPES),op.WIDTH)),film_beta=np.zeros((len(base.TYPES),op.WIDTH)))
    # Shared starting field and ridge head in all arms, identity FiLM.
    h=base.ridge(design(p,d['gs'],d['cs'],levels),d['y'],d['w'])
    p['head']=h[:,1:,:].copy();p['bias']=h[:,0,:].copy()
    m={k:np.zeros_like(v) for k,v in p.items()};v={k:np.zeros_like(x) for k,x in p.items()}
    saved={};history=[]
    for step in range(max(checkpoints)+1):
        loss,grad,data=loss_grad(p,d['gs'],d['cs'],d['y'],d['w'],levels,kind,alpha)
        if step in checkpoints:
            st=checkpoint(p,d,levels,kind,alpha)
            entry={'step':step,'objective':loss,'aux_data_loss':data}
            if observer is not None:entry.update(observer(st))
            else:saved[step]=st
            history.append(entry)
        if step==max(checkpoints):break
        i=step+1
        for k in p:
            m[k]=.9*m[k]+.1*grad[k];v[k]=.999*v[k]+.001*grad[k]**2
            p[k]-=base.LR*(m[k]/(1-.9**i))/(np.sqrt(v[k]/(1-.999**i))+1e-8)
    return saved,history

def choose_step(history):
    require(history and all(np.isfinite(h['validation_mae']) for h in history),'invalid checkpoint scores')
    return min(history,key=lambda h:(h['validation_mae'],h['step']))['step']

def run(rows,graphs,plan):
    by={r['case_id']:r for r in rows};ev=prev.validate_plan(plan,by)
    labels=('R',)+tuple(VARIANTS);out={};evidence=[]
    for mode,(tl,ql) in prev.MODES.items():
        dst={policy:{k:{'old':[],'new':[],'fit':[]} for k in labels} for policy in ('fixed400','selected')}
        for f in plan['folds']:
            fold=f['fold'];fit=[by[c] for c in f['nested_fit_ids']['all_new_groups']]
            test=[by[c] for c in f['test_ids']];new=[by[c] for c in ev]
            gs=lambda rs:[graphs[r['case_id']] for r in rs]
            ti,vi=split_inner(fit,fold);inner=[fit[i] for i in ti];val=[fit[i] for i in vi]
            d=prepare(inner,gs(inner),tl);full=prepare(fit,gs(fit),tl)
            item={'mode':mode,'fold':fold,'fit_ids':[r['case_id'] for r in fit],
                  'inner_fit_ids':[r['case_id'] for r in inner],'inner_validation_ids':[r['case_id'] for r in val],
                  'test_ids':[r['case_id'] for r in test],'evaluation_ids':ev,'train_levels':list(tl),'test_levels':list(ql),'variants':{}}
            states={'fixed400':{},'selected':{}}
            def observer(st):
                a,_=evaluate(st,inner,gs(inner),tl,False);b,_=evaluate(st,val,gs(val),tl,False)
                return {'inner_fit_mae':base.metrics(a)['group_mean_mae'],'validation_mae':base.metrics(b)['group_mean_mae']}
            # Select on inner held groups using only observed training-budget labels.
            for label in VARIANTS:
                print('Fold',fold,mode,label,'inner fit/validation',len(inner),len(val),flush=True)
                _,hist=train(d,tl,42+fold,label,CHECKPOINTS,observer)
                chosen=choose_step(hist)
                print('Fold',fold,mode,label,'selected',chosen,'refit full',len(fit),flush=True)
                wanted=tuple(sorted({chosen,STEPS,0} if label=='S' else {chosen,STEPS}))
                saved,fh=train(full,tl,42+fold,label,wanted)
                states['fixed400'][label]=saved[STEPS];states['selected'][label]=saved[chosen]
                if label=='S':
                    states['fixed400']['R']=saved[0];states['selected']['R']=saved[0]
                item['variants'][label]={'selected_step':chosen,'inner_history':hist,'full_history':fh}
            # Evaluation only after every checkpoint has been fixed for this fold.
            item['models']={}
            for policy,models in states.items():
                item['models'][policy]={}
                for label,st in models.items():
                    part={}
                    for role,rs,levels in [('fit',fit,tl),('old',test,ql),('new',new,ql)]:
                        rec,z=evaluate(st,rs,gs(rs),levels)
                        rec=[r|{'fold':fold} for r in rec]
                        dst[policy][label][role].append(rec) if role!='old' else dst[policy][label][role].extend(rec)
                        part[role]={'case_ids':[r['case_id'] for r in rs],'levels':list(levels),
                                    'fields':z.tolist(),'per_query':{str(u):prev.spectrum(z[:,j,:]) for j,u in enumerate(levels)}}
                    item['models'][policy][label]={'state':v81.serial(st),'latent':part}
            evidence.append(item)
        out[mode]={}
        for policy,models in dst.items():
            conditions={}
            for label,a in models.items():
                old_ids={r['case_id'] for r in rows if r['v3_role']=='v2_train'}
                require(len(a['old'])==len(old_ids) and {r['case_id'] for r in a['old']}==old_ids,'old OOF mismatch')
                require(len(a['new'])==5 and all(len(q)==len(ev) and {r['case_id'] for r in q}==set(ev) for q in a['new']),'new evaluation mismatch')
                fs=[base.summary(rs) for rs in a['fit']];ns=[base.summary(rs) for rs in a['new']]
                conditions[label]={'fit_by_fold':fs,'old_oof':base.summary(a['old']),'new_evaluation_by_fold':ns,
                                   'fit_mean_mae':float(np.mean([q['metrics']['group_mean_mae'] for q in fs])),
                                   'new_mean_mae':float(np.mean([q['metrics']['group_mean_mae'] for q in ns]))}
            contrasts={}
            for a,b in [('S','R'),('T','S'),('U','T'),('V','S'),('W','U'),('W','V'),('W','R')]:
                x,y=conditions[a],conditions[b]
                pairs=[prev.compare(i['cases'],j['cases']) for i,j in zip(x['new_evaluation_by_fold'],y['new_evaluation_by_fold'])]
                contrasts[a+'_minus_'+b]={'old_oof':prev.compare(x['old_oof']['cases'],y['old_oof']['cases']),
                                         'new_by_fold':pairs,'new_mean_delta':float(np.mean([p['group_mean_delta'] for p in pairs])),
                                         'fit_mean_delta':x['fit_mean_mae']-y['fit_mean_mae']}
            out[mode][policy]={'conditions':conditions,'contrasts':contrasts}
        out[mode]['selected_minus_fixed400']={}
        for label in labels:
            x=out[mode]['selected']['conditions'][label];y=out[mode]['fixed400']['conditions'][label]
            pairs=[prev.compare(i['cases'],j['cases']) for i,j in zip(x['new_evaluation_by_fold'],y['new_evaluation_by_fold'])]
            out[mode]['selected_minus_fixed400'][label]={'old_oof':prev.compare(x['old_oof']['cases'],y['old_oof']['cases']),
                                                        'new_by_fold':pairs,'new_mean_delta':float(np.mean([p['group_mean_delta'] for p in pairs]))}
    return {'version':VERSION,'stage':'A.1_loss_film','results':out,'fit_evidence':evidence,
            'limitations':['Exposed held cohorts; no blind claim. 27 new groups evaluated five times, not independent repeats.',
                           'Inner validation uses training budget levels only; sparse 75% labels never select checkpoints.',
                           'Full refit uses selected step count, not inner weights. Fixed400 isolates loss/architecture; selected changes training duration.',
                           'No uncertainty, routing, or live decisions. One base seed; FiLM adds parameters. Huber head IRLS bounded at 50 iterations.']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('artifacts'))
    for k in ('training-dir','profile','v2-sweep','v3-sweep','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--check-only',action='store_true');a=p.parse_args()
    v80.new_output(a.output,a.root,a.training_dir,a.profile)
    require(not any(a.output.resolve().is_relative_to(d.resolve()) for d in (a.v2_sweep,a.v3_sweep)),'output overlaps sweep')
    rows,graphs,v3,paths=prev.inputs(a.root,a.training_dir,a.profile,a.v2_sweep,a.v3_sweep)
    base.categories(rows);by={r['case_id']:r for r in rows}
    for f in v3['plan']['folds']:
        rs=[by[c] for c in f['nested_fit_ids']['all_new_groups']]
        t,v=split_inner(rs,f['fold'])
        print('Fold',f['fold'],'inner groups',len({rs[i]['group_id'] for i in t}),len({rs[i]['group_id'] for i in v}),flush=True)
    print('Input gate PASS: 210 cases, 3360 observations; inner splits verified',flush=True)
    if a.check_only:return
    report=run(rows,graphs,v3['plan'])
    require(all(de.sha(p)==prev.PIN[k] for k,p in paths.items()),'input drift')
    repo=Path(__file__).resolve().parent.parent;mods=(base,prev,ex,op,enc,v81,v80,de,eb)
    report['implementation_sha256']={str(p.relative_to(repo)):de.sha(p) for p in [Path(__file__).resolve()]+[Path(m.__file__).resolve() for m in mods]}
    report['source']=prev.PIN|{'v3_self':v3['manifest_sha256_self']}
    report['protocol']={'variants':VARIANTS,'steps':STEPS,'checkpoints':list(CHECKPOINTS),'delta':DELTA,'weighted_alpha':weights(True).tolist(),
                        'lr':base.LR,'ridge':base.RIDGE,'l2':base.L2,'seed':42,'numpy':np.__version__}
    a.output.parent.mkdir(parents=True,exist_ok=True);eb.write_new(a.output,report)
    for mode in prev.MODES:
        for policy in ('fixed400','selected'):
            print(mode,policy,{k:{'fit':q['fit_mean_mae'],'old':q['old_oof']['metrics']['group_mean_mae'],'new':q['new_mean_mae']} for k,q in report['results'][mode][policy]['conditions'].items()},flush=True)
    print('Wrote',a.output,'SHA256:',de.sha(a.output),flush=True)

if __name__=='__main__':main()
