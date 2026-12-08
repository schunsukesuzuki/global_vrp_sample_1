"""v0.7.1 graph model in native MLX GPU operations; Flax-layout weights.
No JAX imports here. JAX CPU subprocess initializes weights only.
"""
import os,sys,tempfile,subprocess
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from app.neural_features import VDIM,KDIM,EDIM,TOKENS,TOKEN_DIM
from worker import graph_weights as gw

def require_gpu():
    available=mx.is_available(mx.gpu) if hasattr(mx,'is_available') else mx.metal.is_available()
    if not available:raise RuntimeError('MLX Metal GPU unavailable; CPU fallback forbidden')
    mx.set_default_device(mx.gpu)
    if mx.default_device().type!=mx.gpu:raise RuntimeError('MLX GPU not selected')
    a=mx.ones((2,2),dtype=mx.float32);b=a@a;mx.eval(b)
    if not np.array_equal(np.asarray(b),np.full((2,2),2,np.float32)):raise RuntimeError('MLX GPU probe failed')
    return str(mx.default_device())

def to_device(p):
    gw.validate(p);return {k:mx.array(v,dtype=mx.float32) for k,v in p.items()}
def to_host(p):
    mx.eval(*p.values());return {k:np.asarray(v).copy() for k,v in p.items()}
def init_weights(seed):
    python=os.environ.get('GRAPH_JAX_PYTHON',str(Path(__file__).resolve().parents[1]/'.venv-metal/bin/python'))
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'params.npz'
        subprocess.run([python,'-m','scripts.graph_jax_reference','init',str(path),str(seed)],check=True,env={**os.environ,'JAX_PLATFORMS':'cpu'},cwd=Path(__file__).resolve().parents[1])
        return gw.load(path)

# Native tanh-approximate GELU: verified against the analytical gradient on the Mac.
# Do not mix NumPy scalars into this differentiable expression.
gelu = nn.gelu_approx

def forward(p,v,k,e):
    def dense(x,n):return x@p[n+'/kernel']+p[n+'/bias']
    def norm(x,n):
        mean=mx.mean(x,axis=-1,keepdims=True)
        # Flax default fast variance: E[x^2] - E[x]^2, clipped at zero.
        var=mx.maximum(mx.mean(x*x,axis=-1,keepdims=True)-mean*mean,0.)
        return (x-mean)*mx.rsqrt(var+1e-6)*p[n+'/scale']+p[n+'/bias']
    raw=v.reshape(v.shape[:-1]+(TOKENS,TOKEN_DIM));mask=raw[...,-1]>0
    mask=mx.concatenate([mx.ones_like(mask[...,:1]),mask[...,1:]],axis=-1)
    x=dense(raw[...,:-1],'visit_encoder')
    for l in range(2):
        z=norm(x,f'norm{l}');shape=z.shape[:-1]+(4,16)
        q=dense(z,f'q{l}').reshape(shape);kk=dense(z,f'k{l}').reshape(shape);vv=dense(z,f'v{l}').reshape(shape)
        # [batch, head, token, channel] matmul is equivalent to Flax einsum.
        q=mx.swapaxes(q,-3,-2);kk=mx.swapaxes(kk,-3,-2);vv=mx.swapaxes(vv,-3,-2)
        att=mx.softmax(mx.where(mask[...,None,None,:],(q@mx.swapaxes(kk,-2,-1))/4.,-1e4),axis=-1)
        msg=mx.swapaxes(att@vv,-3,-2).reshape(x.shape)
        x=x+dense(msg,f'out{l}');x=x+dense(gelu(dense(norm(x,f'ffnorm{l}'),f'ff{l}')),f'ffout{l}')
    b=gelu(dense(k,'vehicle_encoder'));edge=gelu(dense(e,'edge_encoder'))
    query=dense(mx.concatenate([b,edge],axis=-1),'cross_query');keys=dense(x,'cross_key');values=dense(x,'cross_value')
    weights=mx.softmax(mx.where(mask,mx.sum(query[...,None,:]*keys,axis=-1)/8.,-1e4),axis=-1)
    context=mx.sum(weights[...,None]*values,axis=-2);a=x[...,0,:]
    hidden='Dense_0' if p['Dense_0/kernel'].shape==(320,64) else 'Dense_1';out='Dense_1' if hidden=='Dense_0' else 'Dense_0'
    return dense(gelu(dense(mx.concatenate([a,b,a*b,edge,context],axis=-1),hidden)),out)[...,0]

def loss(p,v,k,e,kn,en):return mx.mean(mx.logaddexp(mx.zeros((),dtype=mx.float32),forward(p,v,kn,en)-forward(p,v,k,e)))
loss_grad=mx.value_and_grad(loss)

def adam(p,g,state):
    t,m,v=state;t+=1
    m={k:.9*m[k]+.1*g[k] for k in p};v={k:.999*v[k]+.001*g[k]*g[k] for k in p}
    p={k:p[k]-3e-4*(m[k]/(1-.9**t))/(mx.sqrt(v[k]/(1-.999**t))+1e-8) for k in p}
    return p,(t,m,v)
def init_adam(p):return (0,{k:mx.zeros_like(a) for k,a in p.items()},{k:mx.zeros_like(a) for k,a in p.items()})

def train(examples,steps,seed):
    require_gpu()
    if not examples:raise ValueError('no valid teacher pairs')
    arrays=[np.stack(x).astype(np.float32) for x in zip(*examples)];rng=np.random.default_rng(seed)
    p=to_device(init_weights(seed));state=init_adam(p);hist=[]
    for step in range(steps):
        idx=rng.integers(len(examples),size=128);l,g=loss_grad(p,*[mx.array(a[idx]) for a in arrays]);p,state=adam(p,g,state)
        mx.eval(l,*p.values(),*state[1].values(),*state[2].values());value=l.item()
        if not np.isfinite(value):raise ValueError('nonfinite training loss')
        if step%10==0 or step==steps-1:hist.append({'step':step+1,'loss':value})
    gw.validate(to_host(p));return p,state,hist

class Predictor:
    def __init__(self,params):self.params=params
    def __call__(self,v,k,e):
        out=[]
        for a in range(0,len(v),128):
            xs=[x[a:a+128] for x in (v,k,e)];n=len(xs[0]);xs=[np.pad(x,((0,128-n),(0,0))) for x in xs]
            r=forward(self.params,*[mx.array(x,dtype=mx.float32) for x in xs]);mx.eval(r);out.extend(np.asarray(r)[:n].tolist())
        r=np.asarray(out)
        if not np.isfinite(r).all():raise ValueError('nonfinite ranker output')
        return r
    def warm(self):self(np.zeros((128,VDIM),np.float32),np.zeros((128,KDIM),np.float32),np.zeros((128,EDIM),np.float32))

def save_checkpoint(path,p,state):
    path.mkdir(parents=True,exist_ok=False);gw.save(path/'params.npz',to_host(p))
    t,m,v=state;np.savez(path/'adam.npz',step=np.asarray(t,dtype=np.int64),**{'m/'+k:a for k,a in to_host(m).items()},**{'v/'+k:a for k,a in to_host(v).items()})
def load_checkpoint(path):return to_device(gw.load(path/'params.npz'))
