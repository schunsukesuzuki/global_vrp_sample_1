"""Small edge-aware Transformer policy with REINFORCE over feasible autoregressive routes.
EARLI-inspired, not the original population GA. One policy update per episode; padded-free demo.
"""
import jax, jax.numpy as jnp, flax.linen as nn, optax, numpy as np
from app.problem import verify

class Policy(nn.Module):
    width:int=64
    @nn.compact
    def __call__(self, x, edges):
        h=nn.Dense(self.width)(x)
        for _ in range(2):
            q=nn.Dense(self.width)(h); k=nn.Dense(self.width)(h); v=nn.Dense(self.width)(h)
            bias=nn.Dense(1)(edges[...,None])[...,0]
            a=nn.softmax(q@k.T/self.width**.5+bias,axis=-1)
            h=nn.LayerNorm()(h+nn.Dense(self.width)(a@v)); h=nn.LayerNorm()(h+nn.Dense(self.width)(nn.gelu(nn.Dense(self.width*2)(h))))
        return h

class Decoder(nn.Module):
    @nn.compact
    def __call__(self, h, row, cur, state):
        query=nn.Dense(h.shape[-1])(jnp.concatenate([h[cur],state])); return h@query/h.shape[-1]**.5+nn.Dense(1)(row[:,None])[...,0]

def arrays(p):
    a=p['nodes']; lat=a[0]['lat']; lon=a[0]['lon']; horizon=p['horizon']; cap=p['capacity']
    x=jnp.array([[(z['lon']-lon)*10,(z['lat']-lat)*10,z['demand']/cap,z['early']/horizon,z['late']/horizon,z['service']/horizon,float(i==0)] for i,z in enumerate(a)],dtype=jnp.float32)
    return x,jnp.asarray(p['matrix'],dtype=jnp.float32)/horizon

encoder=Policy(); decoder=Decoder()

def init(key,p):
    x,e=arrays(p); k1,k2=jax.random.split(key); a=encoder.init(k1,x,e); h=encoder.apply(a,x,e); b=decoder.init(k2,h,e[0],0,jnp.zeros(2)); return dict(enc=a,dec=b)

@jax.jit
def encode(params,x,e): return encoder.apply(params['enc'],x,e)
@jax.jit
def logits(params,h,row,cur,state): return decoder.apply(params['dec'],h,row,cur,state)

def episode(params,p,key):
    x,e=arrays(p); h=encode(params,x,e); n=len(p['nodes']); unseen=set(range(1,n)); routes=[]; trace=[]; m=p['matrix']
    while unseen and len(routes)<p['vehicles']:
        r=[]; cur=0; t=0; cap=p['capacity']
        while unseen:
            mask=np.zeros(n,dtype=bool)
            for i in unseen:
                z=p['nodes'][i]; arrival=max(t+m[cur][i],z['early'])
                mask[i]=z['demand']<=cap and arrival<=z['late'] and arrival+z['service']+m[i][0]<=p['horizon']
            if not mask.any(): break
            state=jnp.array([t/p['horizon'],cap/p['capacity']],dtype=jnp.float32); key,sub=jax.random.split(key)
            l=logits(params,h,e[cur],cur,state); i=int(jax.random.categorical(sub,jnp.where(mask,l,-1e9)))
            trace.append((cur,state,mask,i)); z=p['nodes'][i]; t=max(t+m[cur][i],z['early'])+z['service']; cap-=z['demand']; unseen.remove(i); r.append(i); cur=i
        if not r: break
        routes.append(r)
    return routes,trace

@jax.jit
def loss(params,x,e,cur,state,mask,actions,adv):
    h=encoder.apply(params['enc'],x,e)
    ls=jax.vmap(lambda c,s: decoder.apply(params['dec'],h,e[c],c,s))(cur,state)
    logp=jax.nn.log_softmax(jnp.where(mask,ls,-1e9)); return -adv*jnp.mean(logp[jnp.arange(actions.shape[0]),actions])

@jax.jit
def update(params,opt_state,x,e,cur,state,mask,actions,adv):
    val,grad=jax.value_and_grad(loss)(params,x,e,cur,state,mask,actions,adv); updates,opt_state=optimizer.update(grad,opt_state,params); return optax.apply_updates(params,updates),opt_state,val

optimizer=optax.adam(3e-4)

def train(cases,steps,seed):
    key=jax.random.key(seed); params=init(key,cases[0]); opt=optimizer.init(params); ema=None; history=[]
    for step in range(steps):
        p=cases[step%len(cases)]; key,sub=jax.random.split(key); routes,tr=episode(params,p,sub); v=verify(p,routes)
        reward=-(v['cost'] or 0)/p['horizon'] if v['feasible'] else -20.; ema=reward if ema is None else .9*ema+.1*reward
        if tr:
            cur,states,masks,actions=zip(*tr); x,e=arrays(p); params,opt,val=update(params,opt,x,e,jnp.array(cur),jnp.stack(states),jnp.array(masks),jnp.array(actions),jnp.array(reward-ema,dtype=jnp.float32)); history.append(dict(step=step,reward=reward,loss=float(val)))
    return params,opt,history
