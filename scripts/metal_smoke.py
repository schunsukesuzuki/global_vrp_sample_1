import tempfile
from pathlib import Path
import jax,jax.numpy as jnp, numpy as np,orbax.checkpoint as ocp
from worker.policy import train,episode
from app.problem import demo,verify
import os
print('Devices:',jax.devices()); assert jax.default_backend()==os.getenv('JAX_PLATFORMS','cpu'),jax.default_backend()
ref=np.arange(16,dtype=np.float32).reshape(4,4)
x=jnp.arange(16,dtype=jnp.float32).reshape(4,4); x.block_until_ready()
y=jax.jit(lambda a: jax.lax.scan(lambda c,z:(c+z,c+z),jnp.zeros(4),a)[1])(x); y.block_until_ready()
np.testing.assert_array_equal(np.asarray(x).copy(),ref)
np.testing.assert_allclose(np.asarray(y).copy(),np.cumsum(ref,axis=0))
g=jax.grad(lambda a:jnp.sum(a@a))(x); g.block_until_ready()
np.testing.assert_allclose(np.asarray(g),np.broadcast_to(ref.sum(axis=1)[None,:],ref.shape)+np.broadcast_to(ref.sum(axis=0)[:,None],ref.shape))
np.testing.assert_array_equal(np.asarray(x).copy(),ref)
print('Scan, input immutability and gradient: PASS')
p=demo('NA',999,8); params,opt,history=train([p],2,42); r,_=episode(params,p,jax.random.key(1)); assert verify(p,r)['feasible']; assert history
with tempfile.TemporaryDirectory() as d:
    ck=ocp.PyTreeCheckpointer(); target=str(Path(d)/'ck'); ck.save(target,{'params':params,'optimizer':opt}); restored=ck.restore(target); r2,_=episode(restored['params'],p,jax.random.key(1)); assert r2==r
print(jax.default_backend(), 'policy + RL + checkpoint smoke passed')
