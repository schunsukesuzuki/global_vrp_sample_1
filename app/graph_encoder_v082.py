"""v0.8.2 controlled graph encoder scaling; original graph input and normalization."""
import math
import numpy as np
from app.graph_encoder_v081 import graph_input, group_weights, normalizer, prepare, NODE_NAMES, forward

STEPS=2000
LR=.01
L2=.01
VAR_FLOOR=.2
EPS=1e-6

def names(latent):
    return tuple('graph_latent_%d'%i for i in range(latent))

def diversity(z,weights):
    """Weighted covariance regularizer and analytic derivative w.r.t. embeddings."""
    centered=z-(weights[:,None]*z).sum(0)
    cov=(centered*weights[:,None]).T@centered
    d=z.shape[1]
    sd=np.sqrt(np.diag(cov)+EPS)
    short=np.maximum(VAR_FLOOR-sd,0.)
    off=cov-np.diag(np.diag(cov))
    denom=max(1,d*(d-1))
    loss=float(np.mean(short**2)+np.sum(off**2)/denom)
    dc=np.diag(-short/(d*sd))+2*off/denom
    dz=2*weights[:,None]*(centered@dc)
    return loss,dz

def init(seed,scalar_dim,targets,hidden,latent):
    rng=np.random.default_rng(seed)
    def w(a,b):return rng.normal(0,1/math.sqrt(a),(a,b))
    return {'w1':w(3*len(NODE_NAMES),hidden),'b1':np.zeros(hidden),
            'w2':w(3*hidden,latent),'b2':np.zeros(latent),
            'head':w(scalar_dim+latent,targets),'bias':np.zeros(targets)}

def loss_grad(params,graphs,scalar,y,weights,regularize=False):
    grads={k:np.zeros_like(v) for k,v in params.items()}
    loss=0.
    latent=params['b2'].size
    outputs=[forward(params,g) for g in graphs]
    extra=0.; dz_extra=np.zeros((len(graphs),latent))
    if regularize:
        extra,dz_extra=diversity(np.array([o[0] for o in outputs]),weights)
    for i,((z,(x,out,inc,h,a,v)),s,target,w) in enumerate(zip(outputs,scalar,y,weights)):
        inp=np.concatenate([s,z]);err=inp@params['head']+params['bias']-target
        loss+=w*float(np.mean(err**2))
        dy=2*w*err/len(target)
        grads['head']+=np.outer(inp,dy);grads['bias']+=dy
        dz=(params['head']@dy)[-latent:]+dz_extra[i]
        dv=(1-v*v)*dz[None,:]/len(v)
        grads['w2']+=a.T@dv;grads['b2']+=dv.sum(0)
        da=dv@params['w2'].T
        d0,d1,d2=np.split(da,3,axis=1)
        dh=(d0+out.T@d1+inc.T@d2)*(1-h*h)
        grads['w1']+=x.T@dh;grads['b1']+=dh.sum(0)
    data_loss=loss
    for k in ('w1','w2','head'):
        loss+=L2*float(np.sum(params[k]**2))
        grads[k]+=2*L2*params[k]
    return loss+extra,grads,{'data_mse':data_loss,'diversity_penalty':extra,'l2_penalty':loss-data_loss}

def fit(graphs,scalar,y,groups,seed,hidden,latent,regularize=False,steps=STEPS):
    scalar=np.asarray(scalar,float);y=np.asarray(y,float)
    if len(graphs)!=len(scalar) or len(y)!=len(graphs) or len(groups)!=len(graphs) or not len(graphs) or steps<1:
        raise ValueError('fit inventory mismatch')
    weights=group_weights(groups);mu,sd=normalizer(graphs,weights)
    sm=(weights[:,None]*scalar).sum(0);ss=np.maximum(np.sqrt((weights[:,None]*(scalar-sm)**2).sum(0)),.1)
    ym=(weights[:,None]*y).sum(0);ys=np.maximum(np.sqrt((weights[:,None]*(y-ym)**2).sum(0)),.025)
    s=(scalar-sm)/ss;t=(y-ym)/ys
    graphs=[prepare(g,mu,sd) for g in graphs]
    params=init(seed,s.shape[1],t.shape[1],hidden,latent);random={k:v.copy() for k,v in params.items()}
    first={k:np.zeros_like(v) for k,v in params.items()};second={k:np.zeros_like(v) for k,v in params.items()}
    history=[];checkpoints={}
    for step in range(1,steps+1):
        loss,grad,parts=loss_grad(params,graphs,s,t,weights,regularize)
        if not math.isfinite(loss) or any(not np.isfinite(g).all() for g in grad.values()):raise ValueError('nonfinite optimization')
        if step==1 or (step-1)%100==0:history.append({'step':step-1,'loss':loss,**parts})
        for k in params:
            first[k]=.9*first[k]+.1*grad[k];second[k]=.999*second[k]+.001*grad[k]**2
            params[k]-=LR*(first[k]/(1-.9**step))/(np.sqrt(second[k]/(1-.999**step))+1e-8)
        if step in (200,1000):checkpoints[str(step)]={k:v.copy() for k,v in params.items()}
    loss,_,parts=loss_grad(params,graphs,s,t,weights,regularize)
    if not math.isfinite(loss):raise ValueError('nonfinite final loss')
    history.append({'step':steps,'loss':loss,**parts})
    return {'mean':mu,'scale':sd,'scalar_mean':sm,'scalar_scale':ss,'target_mean':ym,'target_scale':ys,
            'learned':params,'random':random,'history':history,'checkpoints':checkpoints}

def encode(state,g,kind):
    z,_=forward(state[kind],prepare(g,state['mean'],state['scale']))
    if not np.isfinite(z).all():raise ValueError('nonfinite embedding')
    return dict(zip(names(len(z)),z.tolist()))

def spectrum(z):
    z=np.asarray(z,float)
    ev=np.linalg.svd(z-z.mean(0),compute_uv=False)**2
    total=float(ev.sum())
    return {'pc1_fraction':float(ev[0]/total) if total else 0.,
            'participation_ratio':float(total**2/(ev@ev)) if total else 0.,
            'total_variance':total/max(1,len(z)-1),
            'singular_values_squared':ev.tolist()}
