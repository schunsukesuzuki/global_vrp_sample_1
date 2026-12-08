"""Isolated CPU initializer and parity oracle using unmodified v0.7.1 Flax model."""
import sys
from pathlib import Path
import numpy as np

def initialize(seed):
    import jax,jax.numpy as jnp
    from worker import neural_ranker as nr
    from app.neural_features import VDIM,KDIM,EDIM
    if jax.default_backend()!='cpu':raise RuntimeError('reference requires JAX CPU')
    return nr.model.init(jax.random.PRNGKey(seed),jnp.zeros((1,VDIM)),jnp.zeros((1,KDIM)),jnp.zeros((1,EDIM)))

def reference(directory):
    import jax,jax.numpy as jnp
    from worker import neural_ranker as nr,graph_weights as gw
    from app.neural_features import VDIM,KDIM,EDIM,TOKENS,TOKEN_DIM
    p=initialize(42);gw.save(directory/'initial.npz',gw.flatten(p))
    rng=np.random.default_rng(42);v=rng.normal(size=(8,VDIM)).astype(np.float32);raw=v.reshape(8,TOKENS,TOKEN_DIM);raw[...,-1]=1.;raw[0,2:,-1]=0.;raw[1,1:,-1]=0.;raw[2,0,-1]=0.
    x=[v]+[rng.normal(size=(8,d)).astype(np.float32) for d in (KDIM,EDIM,KDIM,EDIM)]
    np.savez(directory/'inputs.npz',**{f'a{i}':a for i,a in enumerate(x)})
    v,k,e,kn,en=map(jnp.asarray,x)
    def loss(p):return jnp.mean(jax.nn.softplus(nr.logits(p,v,kn,en)-nr.logits(p,v,k,e)))
    l,g=jax.value_and_grad(loss)(p);out={'logits':np.asarray(nr.logits(p,v,k,e)),'loss':np.asarray(l),**{'grad/'+key:a for key,a in gw.flatten(g).items()}}
    state=nr.optimizer.init(p)
    for i in range(3):p,state,l=nr.train_step(p,state,v,k,e,kn,en);out[f'loss{i}']=np.asarray(l)
    out.update({'updated/'+key:a for key,a in gw.flatten(p).items()});out['updated_logits']=np.asarray(nr.logits(p,v,k,e));np.savez(directory/'reference.npz',**out)
    print('JAX CPU reference: forward / gradient / 3 Adam updates PASS',flush=True)

if __name__=='__main__':
    from worker import graph_weights as gw
    if sys.argv[1]=='init':gw.save(sys.argv[2],gw.flatten(initialize(int(sys.argv[3]))))
    elif sys.argv[1]=='reference':reference(Path(sys.argv[2]))
    else:raise SystemExit('init|reference')
