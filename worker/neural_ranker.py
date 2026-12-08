"""Flax local graph transformer with vehicle cross-attention, pairwise ranking loss, Orbax checkpoint."""
import jax,jax.numpy as jnp,flax.linen as nn,optax,numpy as np
from app.neural_features import VDIM,KDIM,EDIM,TOKENS,TOKEN_DIM

class Ranker(nn.Module):
    width:int=64
    @nn.compact
    def __call__(self,v,k,e):
        # Ego graph: center plus eight directed travel-time neighbors, masked padding.
        raw=v.reshape(v.shape[:-1]+(TOKENS,TOKEN_DIM));mask=raw[...,-1]>0
        # Center always valid (also for fixed-shape warmup rows).
        mask=jnp.concatenate((jnp.ones_like(mask[...,:1]),mask[...,1:]),axis=-1)
        x=nn.Dense(self.width,name='visit_encoder')(raw[...,:-1])
        for layer in range(2):
            z=nn.LayerNorm(name=f'norm{layer}')(x)
            # Explicit multi-head masked self-attention on sparse ego graph.
            q=nn.Dense(self.width,name=f'q{layer}')(z).reshape(z.shape[:-1]+(4,16))
            kk=nn.Dense(self.width,name=f'k{layer}')(z).reshape(z.shape[:-1]+(4,16))
            vv=nn.Dense(self.width,name=f'v{layer}')(z).reshape(z.shape[:-1]+(4,16))
            att=jnp.einsum('...ihd,...jhd->...hij',q,kk)/4.
            att=jax.nn.softmax(jnp.where(mask[...,None,None,:],att,-1e4),axis=-1)
            msg=jnp.einsum('...hij,...jhd->...ihd',att,vv).reshape(x.shape)
            x=x+nn.Dense(self.width,name=f'out{layer}')(msg)
            x=x+nn.Dense(self.width,name=f'ffout{layer}')(nn.gelu(nn.Dense(128,name=f'ff{layer}')(nn.LayerNorm(name=f'ffnorm{layer}')(x))))
        b=nn.gelu(nn.Dense(self.width,name='vehicle_encoder')(k))
        edge=nn.gelu(nn.Dense(self.width,name='edge_encoder')(e))
        query=nn.Dense(self.width,name='cross_query')(jnp.concatenate((b,edge),axis=-1))
        keys=nn.Dense(self.width,name='cross_key')(x);values=nn.Dense(self.width,name='cross_value')(x)
        weights=jax.nn.softmax(jnp.where(mask,jnp.einsum('...d,...jd->...j',query,keys)/8.,-1e4),axis=-1)
        context=jnp.einsum('...j,...jd->...d',weights,values)
        a=x[...,0,:];h=jnp.concatenate((a,b,a*b,edge,context),axis=-1)
        return nn.Dense(1)(nn.gelu(nn.Dense(self.width)(h)))[...,0]
model=Ranker();optimizer=optax.adam(3e-4)
@jax.jit
def logits(params,v,k,e):return model.apply(params,v,k,e)
@jax.jit
def train_step(params,state,v,k,e,kn,en):
    def loss(p):return jnp.mean(jax.nn.softplus(logits(p,v,kn,en)-logits(p,v,k,e)))
    l,g=jax.value_and_grad(loss)(params);u,state=optimizer.update(g,state,params);return optax.apply_updates(params,u),state,l

def train(examples,steps,seed):
    if not examples:raise ValueError('no valid teacher pairs')
    arrays=[np.stack(x).astype(np.float32) for x in zip(*examples)];rng=np.random.default_rng(seed)
    params=model.init(jax.random.PRNGKey(seed),jnp.zeros((1,VDIM)),jnp.zeros((1,KDIM)),jnp.zeros((1,EDIM)));state=optimizer.init(params);hist=[]
    for step in range(steps):
        idx=rng.integers(len(examples),size=128);params,state,loss=train_step(params,state,*[jnp.asarray(a[idx]) for a in arrays]);value=float(loss)
        if not np.isfinite(value):raise ValueError('nonfinite training loss')
        if step%10==0 or step==steps-1:hist.append({'step':step+1,'loss':value})
    return params,state,hist

class Predictor:
    def __init__(self,params):self.params=jax.tree_util.tree_map(lambda x:jax.device_put(x),params)
    def __call__(self,v,k,e):
        # Fixed shape chunks avoid JIT recompilation for fleet sizes. Padding masked on host.
        out=[]
        for a in range(0,len(v),128):
            xs=[x[a:a+128] for x in (v,k,e)];n=len(xs[0]);xs=[np.pad(x,((0,128-n),(0,0))) for x in xs];out.extend(np.asarray(logits(self.params,*map(jnp.asarray,xs)))[:n].tolist())
        r=np.asarray(out)
        if not np.isfinite(r).all():raise ValueError('nonfinite ranker output')
        return r
    def warm(self):self(np.zeros((128,VDIM),np.float32),np.zeros((128,KDIM),np.float32),np.zeros((128,EDIM),np.float32))
