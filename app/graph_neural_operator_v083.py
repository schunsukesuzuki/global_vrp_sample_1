"""v0.8.3: query-conditioned graph neural integral operator.

The learned finite-sensor map G -> (b -> R^4 per arm) uses a budget-conditioned
node kernel and mean quadrature, not a fixed pooled embedding.
NumPy CPU, explicit derivatives, conditional Bayesian readout.
"""
import math
import numpy as np
from app import graph_encoder_v081 as g, algorithm_selector as base, portfolio as pf

HIDDEN=12
WIDTH=16
STEPS=400
LR=.005
L2=.01
RHO=base.RHO
DRAWS=base.DRAWS


def budget_features(budgets):
    b=np.asarray(budgets,float)
    if b.ndim!=1 or not len(b) or not np.isfinite(b).all() or np.any((b<.25)|(b>1)):
        raise ValueError('budget queries must lie in [0.25,1]')
    return np.stack([np.log(b),b-.625],axis=1)


def init(seed):
    rng=np.random.default_rng(seed)
    def w(a,b):return rng.normal(0,1/math.sqrt(a),(a,b))
    return {'w1':w(36,HIDDEN),'b1':np.zeros(HIDDEN),
            'w2':w(3*HIDDEN,WIDTH),'q':w(2,WIDTH),'b2':np.zeros(WIDTH),
            'head':rng.normal(0,1/math.sqrt(10+WIDTH),(4,10+WIDTH,4)),
            'bias':np.zeros((4,4))}


def forward(p,graph,budgets):
    x,out,inc=graph
    q=budget_features(budgets)
    h=np.tanh(x@p['w1']+p['b1'])
    a=np.concatenate([h,out@h,inc@h],axis=1)
    v=np.tanh((a@p['w2'])[None,:,:]+(q@p['q'])[:,None,:]+p['b2'])
    return v.mean(1),(x,out,inc,h,a,q,v)


def scalar_graph(s):
    """Non-graph control with a one-node field of standardized scalar features."""
    x=np.zeros((1,36));x[0,:len(s)]=s
    return x,np.zeros((1,1)),np.zeros((1,1))


def weights(groups):
    return g.group_weights(groups)


def normalize(graphs,scalar,targets,groups):
    w=weights(groups)
    mu,sd=g.normalizer(graphs,w)
    sm=w@scalar;ss=np.maximum(np.sqrt(w@((scalar-sm)**2)),.1)
    ym=np.einsum('i,iaqt->at',w,targets)/targets.shape[2]
    ys=np.maximum(np.sqrt(np.einsum('i,iaqt->at',w,(targets-ym[None,:,None,:])**2)/targets.shape[2]),[.025,.025,.1,.1])
    return {'mean':mu,'scale':sd,'scalar_mean':sm,'scalar_scale':ss,'target_mean':ym,'target_scale':ys}


def loss_grad(p,graphs,scalar,y,w,budgets):
    grads={k:np.zeros_like(v) for k,v in p.items()};loss=0.
    for graph,s,t,weight in zip(graphs,scalar,y,w):
        z,(x,out,inc,h,a,q,v)=forward(p,graph,budgets)
        inp=np.concatenate([np.broadcast_to(s,(len(z),len(s))),z],axis=1)
        err=np.einsum('qd,adt->aqt',inp,p['head'])+p['bias'][:,None,:]-t
        loss+=weight*float(np.mean(err**2))
        dy=2*weight*err/err.size
        grads['head']+=np.einsum('qd,aqt->adt',inp,dy)
        grads['bias']+=dy.sum(1)
        dz=np.einsum('adt,aqt->qd',p['head'],dy)[:,-WIDTH:]
        dv=(1-v*v)*dz[:,None,:]/v.shape[1]
        grads['w2']+=a.T@dv.sum(0)
        grads['q']+=q.T@dv.sum(1)
        grads['b2']+=dv.sum((0,1))
        da=dv.sum(0)@p['w2'].T
        d0,d1,d2=np.split(da,3,axis=1)
        dh=(d0+out.T@d1+inc.T@d2)*(1-h*h)
        grads['w1']+=x.T@dh;grads['b1']+=dh.sum(0)
    data_loss=loss
    for k in ('w1','w2','q','head'):
        loss+=L2*float(np.sum(p[k]**2))
        grads[k]+=2*L2*p[k]
    return loss,grads,data_loss


def fit_encoder(graphs,scalar,targets,groups,budgets,seed,steps=STEPS):
    scalar=np.asarray(scalar,float);targets=np.asarray(targets,float)
    if scalar.shape!=(len(graphs),10) or targets.shape!=(len(graphs),4,len(budgets),4) or len(groups)!=len(graphs) or not len(graphs):
        raise ValueError('invalid fit inventory')
    if not np.isfinite(scalar).all() or not np.isfinite(targets).all() or steps<1:
        raise ValueError('invalid fit values')
    norm=normalize(graphs,scalar,targets,groups)
    s=(scalar-norm['scalar_mean'])/norm['scalar_scale']
    y=(targets-norm['target_mean'][None,:,None,:])/norm['target_scale'][None,:,None,:]
    gs=[g.prepare(x,norm['mean'],norm['scale']) for x in graphs]
    p=init(seed);random={k:v.copy() for k,v in p.items()}
    first={k:np.zeros_like(v) for k,v in p.items()};second={k:np.zeros_like(v) for k,v in p.items()}
    history=[];w=weights(groups)
    for i in range(1,steps+1):
        loss,grad,data=loss_grad(p,gs,s,y,w,budgets)
        if not math.isfinite(loss) or any(not np.isfinite(v).all() for v in grad.values()):
            raise ValueError('nonfinite operator training')
        if i==1 or (i-1)%50==0:history.append({'step':i-1,'loss':loss,'data_mse':data})
        for k in p:
            first[k]=.9*first[k]+.1*grad[k]
            second[k]=.999*second[k]+.001*grad[k]**2
            p[k]-=LR*(first[k]/(1-.9**i))/(np.sqrt(second[k]/(1-.999**i))+1e-8)
    loss,_,data=loss_grad(p,gs,s,y,w,budgets)
    if not math.isfinite(loss):raise ValueError('nonfinite final loss')
    history.append({'step':steps,'loss':loss,'data_mse':data})
    return {'normalization':norm,'random':random,'learned':p,'history':history}


def field(state,graph,scalar,budgets,kind):
    n=state['normalization']
    s=(np.asarray(scalar)-n['scalar_mean'])/n['scalar_scale']
    if kind=='scalar_random':
        gs=scalar_graph(s);p=state['random']
    elif kind in ('graph_random','graph_learned'):
        gs=g.prepare(graph,n['mean'],n['scale'])
        p=state['learned' if kind=='graph_learned' else 'random']
    elif kind=='scalar_linear':
        return np.zeros((len(budgets),0))
    else:raise ValueError('unknown operator')
    z,_=forward(p,gs,budgets)
    if not np.isfinite(z).all():raise ValueError('nonfinite field')
    return z


def design(s,z,budgets):
    b=budget_features(budgets)[:,0]
    return np.column_stack([np.ones(len(b)),np.broadcast_to(s,(len(b),len(s))),b,b*s[2],b*s[3],z])


def fit_head(state,graphs,scalar,targets,budgets,kind):
    """Same case-block normal-inverse-gamma readout as the prior selector.
    The nonlinear budget field replaces a budget-independent graph embedding.
    """
    scalar=np.asarray(scalar,float);targets=np.asarray(targets,float)
    n=state['normalization'];s=(scalar-n['scalar_mean'])/n['scalar_scale']
    z=np.stack([field(state,g,x,budgets,kind) for g,x in zip(graphs,scalar)])
    if z.shape[-1]:
        zm=z.mean((0,1));zs=np.maximum(z.std((0,1)),.1)
    else:zm=np.zeros(0);zs=np.ones(0)
    X=np.stack([design(x,(v-zm)/zs,budgets) for x,v in zip(s,z)])
    q=len(budgets);N=len(X)
    L=np.linalg.cholesky((1-RHO)*np.eye(q)+RHO*np.ones((q,q)))
    def whiten(v):return np.concatenate([np.linalg.solve(L,block) for block in v],axis=0)
    Xw=whiten(X);P=np.diag([.25]+[4.]*(X.shape[-1]-1));V=np.linalg.inv(P+Xw.T@Xw)
    model={'kind':kind,'field_mean':zm,'field_scale':zs,'cov':V,'arms':[],
           'fit_scalar_z':s,'fit_flags':sorted(set(scalar[:,9].tolist()))}
    # OOD gate uses original scalar geometry, common across all conditions.
    dist=np.sqrt(((s[:,None]-s[None,:])**2).mean(2));np.fill_diagonal(dist,np.inf)
    model['ood_threshold']=max(1.,float(np.quantile(dist.min(1),.95))*1.5)
    for j in range(len(pf.ARMS)):
        y=targets[:,j];ym=y.mean((0,1));ys=np.maximum(y.std((0,1)),[.025,.025,.1,.1])
        yw=whiten((y-ym)/ys);coef=V@Xw.T@yw
        beta=2+.5*np.sum((yw-Xw@coef)**2,axis=0)+.5*np.sum(coef*(P@coef),axis=0)
        model['arms'].append({'center':ym,'scale':ys,'coef':coef,'alpha':3+N*q/2,'beta':beta})
    return model


def posterior(state,model,graph,scalar,budgets,n,k,seed):
    norm=state['normalization'];s=(np.asarray(scalar)-norm['scalar_mean'])/norm['scalar_scale']
    z=field(state,graph,scalar,budgets,model['kind'])
    X=design(s,(z-model['field_mean'])/model['field_scale'],budgets)
    rng=np.random.default_rng(seed);out={};intervals={}
    for a,m in zip(pf.ARMS,model['arms']):
        sig=np.sqrt(1/rng.gamma(m['alpha'],1/m['beta'],size=(DRAWS,4)))
        coef=m['coef'][None,:,:]+(np.linalg.cholesky(model['cov'])@rng.normal(size=(DRAWS,X.shape[1],4)))*sig[:,None,:]
        noise=(math.sqrt(RHO)*rng.normal(size=(DRAWS,1,4))+math.sqrt(1-RHO)*rng.normal(size=(DRAWS,len(budgets),4)))*sig[:,None,:]
        y=(X@coef+noise)*m['scale']+m['center']
        v=np.stack([np.rint(np.clip(y[:,:,0],0,1)*n),np.rint(np.clip(y[:,:,1],0,1)*k),np.rint(np.expm1(np.clip(y[:,:,2],0,25))*n)],axis=-1)
        v[:,:,1]=np.minimum(v[:,:,1],n-v[:,:,0])
        v[:,:,1]=np.where(v[:,:,0]<n,np.maximum(v[:,:,1],1),0)
        v[:,:,2]=np.where(v[:,:,0]==n,0,v[:,:,2])
        for j,b in enumerate(budgets):
            obj=v[:,j,:][:,[0,1,2] if scalar[9] else [0,2]]
            out[a,j+1]=obj
            intervals[a,j+1]=np.quantile(obj,[.05,.5,.95],axis=0)
    distance=float(np.sqrt(((model['fit_scalar_z']-s)**2).mean(1)).min())
    return out,intervals,distance


def choose(model,draws,scalar,distance,cap):
    opts=base.allocations(cap);uniform=pf.allocation(cap);ui=opts.index(uniform)
    vals=np.stack([base.best_draw(draws,c,cap//4) for c in opts])
    wins=base.less(vals[:,None],vals[None,:]);losses=base.less(vals[None,:],vals[:,None])
    score=(wins+.5*(~wins&~losses)).mean(axis=(1,2));win=wins[:,ui].mean(1);loss=losses[:,ui].mean(1)
    i=max(range(len(opts)),key=lambda j:(score[j],sum(v>0 for v in opts[j].values()),-j))
    selected=i;reason='posterior advantage'
    if distance>model['ood_threshold'] or scalar[9] not in model['fit_flags']:
        selected=ui;reason='out_of_distribution'
    elif i==ui or win[i]<base.MIN_WIN or win[i]-loss[i]<base.MIN_MARGIN:
        selected=ui;reason='insufficient_posterior_advantage'
    return opts[selected],reason
