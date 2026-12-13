"""Small, supervised directed message-passing graph encoder (NumPy CPU).

No dependencies beyond NumPy. Encoder and auxiliary head use fit cases only.
The Bayesian head conditions on the fitted embedding; encoder uncertainty is not propagated.
"""
import math
import numpy as np
from collections import Counter
from app import fleet_schema

SAMPLE=128
K=8
HIDDEN=12
LATENT=6
LATENT_NAMES=tuple('graph_latent_%d'%i for i in range(LATENT))
STEPS=200
LR=.01
L2=.01
NODE_NAMES=('visit_fraction','log_service_seconds','local_capacity_pressure','capacity_eligibility',
            'window_fraction','log_window_width_hours','log_start_proximity','log_end_proximity',
            'has_start','has_end','log_nearest_out','log_nearest_in')


def graph_input(p):
    """Unique visit locations; aggregate visits at a location, preserve directed travel.
    Deterministic coordinate sampling, source index tie-break; not full permutation invariance.
    Capacity pressure uses total local demand / total fleet capacity per named dimension.
    """
    visits=p['visits'];fleet=p['fleet'];m=p['travel_seconds'];loc=p['locations']
    grouped={}
    for v in visits:grouped.setdefault(v['location'],[]).append(v)
    ids=sorted(grouped,key=lambda i:(loc[i]['lat'],loc[i]['lng'],i))
    if len(ids)>SAMPLE:ids=[ids[i*(len(ids)-1)//(SAMPLE-1)] for i in range(SAMPLE)]
    n=len(ids)
    if not n or not fleet:raise ValueError('empty problem')
    cs=[fleet_schema.quantity(v.get('capacity')) for v in fleet]
    caps={d:sum(c.get(d,0) for c in cs) for d in {d for c in cs for d in c}}
    starts={v['start_location'] for v in fleet if v.get('start_location') is not None}
    ends={v['end_location'] for v in fleet if v.get('end_location') is not None}
    a=np.array([[m[i][j] for j in ids] for i in ids],dtype=float)
    def adjacency(a):
        w=np.zeros_like(a)
        if n>1:
            b=a.copy();np.fill_diagonal(b,np.inf)
            idx=np.argsort(b,axis=1,kind='stable')[:,:min(K,n-1)]
            d=np.take_along_axis(b,idx,axis=1)
            # Fixed positive travel-sensitive weights; each row sums to one.
            weights=1/(1+d/3600)
            w[np.arange(n)[:,None],idx]=weights/weights.sum(1,keepdims=True)
            nearest=d[:,0]
        else:nearest=np.zeros(n)
        return w,nearest
    out,near=adjacency(a);inc,near_in=adjacency(a.T)
    x=[]
    for j,i in enumerate(ids):
        vs=grouped[i];dem=[fleet_schema.quantity(v.get('demand')) for v in vs]
        pressure=max((float(sum(d.get(k,0) for d in dem)/v) for k,v in caps.items() if v>0),default=0.)
        eligible=sum(sum(all(d.get(k,0)<=v for k,v in c.items()) for c in cs)/len(cs) for d in dem)/len(vs)
        windows=[w['end']-w['start'] for v in vs for w in (v.get('time_windows') or []) if w.get('start') is not None and w.get('end') is not None]
        x.append([len(vs)/len(visits),math.log1p(sum(v['duration'] for v in vs)),math.log1p(pressure),eligible,
                  sum(bool(v.get('time_windows')) for v in vs)/len(vs),math.log1p(float(np.median(windows))/3600) if windows else 0.,
                  math.log1p(min(m[d][i] for d in starts)) if starts else 0.,
                  math.log1p(min(m[i][d] for d in ends)) if ends else 0.,float(bool(starts)),float(bool(ends)),
                  math.log1p(near[j]),math.log1p(near_in[j])])
    x=np.array(x,float)
    if x.shape!=(n,len(NODE_NAMES)) or not np.isfinite(x).all():raise ValueError('invalid node features')
    return {'x':x,'out':out,'in':inc}


def group_weights(groups):
    c=Counter(groups)
    return np.array([1/(len(c)*c[g]) for g in groups])


def normalizer(graphs,weights):
    mean=sum(w*g['x'].mean(0) for w,g in zip(weights,graphs))
    var=sum(w*((g['x']-mean)**2).mean(0) for w,g in zip(weights,graphs))
    return mean,np.maximum(np.sqrt(var),.1)


def prepare(g,mean,scale):
    x=(g['x']-mean)/scale
    return np.concatenate([x,g['out']@x,g['in']@x],axis=1),g['out'],g['in']


def init(seed,scalar_dim,targets):
    rng=np.random.default_rng(seed)
    def w(a,b):return rng.normal(0,1/math.sqrt(a),(a,b))
    return {'w1':w(3*len(NODE_NAMES),HIDDEN),'b1':np.zeros(HIDDEN),
            'w2':w(3*HIDDEN,LATENT),'b2':np.zeros(LATENT),
            'head':w(scalar_dim+LATENT,targets),'bias':np.zeros(targets)}


def forward(params,graph):
    x,out,inc=graph
    h=np.tanh(x@params['w1']+params['b1'])
    a=np.concatenate([h,out@h,inc@h],axis=1)
    v=np.tanh(a@params['w2']+params['b2'])
    return v.mean(0),(x,out,inc,h,a,v)


def loss_grad(params,graphs,scalar,y,weights):
    """Group-balanced auxiliary curve regression; analytic reverse pass."""
    grads={k:np.zeros_like(v) for k,v in params.items()}
    loss=0.
    for g,s,target,w in zip(graphs,scalar,y,weights):
        z,(x,out,inc,h,a,v)=forward(params,g)
        inp=np.concatenate([s,z]);err=inp@params['head']+params['bias']-target
        loss+=w*float(np.mean(err**2))
        dy=2*w*err/len(target)
        grads['head']+=np.outer(inp,dy);grads['bias']+=dy
        dz=(params['head']@dy)[-LATENT:]
        dv=(1-v*v)*dz[None,:]/len(v)
        grads['w2']+=a.T@dv;grads['b2']+=dv.sum(0)
        da=dv@params['w2'].T
        d0,d1,d2=np.split(da,3,axis=1)
        dh=(d0+out.T@d1+inc.T@d2)*(1-h*h)
        grads['w1']+=x.T@dh;grads['b1']+=dh.sum(0)
    for k in ('w1','w2','head'):
        loss+=L2*float(np.sum(params[k]**2))
        grads[k]+=2*L2*params[k]
    return loss,grads


def fit(graphs,scalar,y,groups,seed):
    """Full-batch deterministic Adam; no test/calibration inputs or early stopping."""
    scalar=np.asarray(scalar,float);y=np.asarray(y,float)
    if len(graphs)!=len(scalar) or len(y)!=len(graphs) or len(groups)!=len(graphs) or not len(graphs):
        raise ValueError('fit inventory mismatch')
    weights=group_weights(groups);mu,sd=normalizer(graphs,weights)
    sm=(weights[:,None]*scalar).sum(0);ss=np.maximum(np.sqrt((weights[:,None]*(scalar-sm)**2).sum(0)),.1)
    ym=(weights[:,None]*y).sum(0);ys=np.maximum(np.sqrt((weights[:,None]*(y-ym)**2).sum(0)),.025)
    s=(scalar-sm)/ss;t=(y-ym)/ys
    graphs=[prepare(g,mu,sd) for g in graphs]
    params=init(seed,s.shape[1],t.shape[1]);random={k:v.copy() for k,v in params.items()}
    first={k:np.zeros_like(v) for k,v in params.items()};second={k:np.zeros_like(v) for k,v in params.items()}
    history=[]
    for step in range(1,STEPS+1):
        loss,grad=loss_grad(params,graphs,s,t,weights)
        if not math.isfinite(loss):raise ValueError('nonfinite training loss')
        if step==1 or step%25==0:history.append({'step':step-1,'loss':loss})
        for k in params:
            first[k]=.9*first[k]+.1*grad[k];second[k]=.999*second[k]+.001*grad[k]**2
            params[k]-=LR*(first[k]/(1-.9**step))/(np.sqrt(second[k]/(1-.999**step))+1e-8)
    loss,_=loss_grad(params,graphs,s,t,weights)
    if not math.isfinite(loss):raise ValueError('nonfinite final loss')
    history.append({'step':STEPS,'loss':loss})
    return {'mean':mu,'scale':sd,'scalar_mean':sm,'scalar_scale':ss,'target_mean':ym,'target_scale':ys,
            'learned':params,'random':random,'history':history}


def encode(state,g,kind):
    z,_=forward(state[kind],prepare(g,state['mean'],state['scale']))
    if not np.isfinite(z).all():raise ValueError('nonfinite embedding')
    return dict(zip(LATENT_NAMES,z.tolist()))
