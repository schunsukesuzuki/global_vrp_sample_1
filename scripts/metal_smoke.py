import tempfile
from pathlib import Path
import jax,jax.numpy as jnp, numpy as np,orbax.checkpoint as ocp
from worker.policy import train,episode
from app.problem import demo,verify
print('Devices:',jax.devices()); assert jax.default_backend()=='mps',jax.default_backend()
x=jnp.arange(16,dtype=jnp.float32).reshape(4,4)
y=jax.jit(lambda a: jax.lax.scan(lambda c,z:(c+z,c+z),jnp.zeros(4),a)[1])(x)
np.testing.assert_allclose(np.asarray(y),np.cumsum(np.asarray(x),axis=0)); g=jax.grad(lambda a:jnp.sum(a@a))(x); assert np.isfinite(np.asarray(g)).all()
p=demo('NA',999,8); params,opt,history=train([p],2,42); r,_=episode(params,p,jax.random.key(1)); assert verify(p,r)['feasible']; assert history
with tempfile.TemporaryDirectory() as d:
    ck=ocp.PyTreeCheckpointer(); target=str(Path(d)/'ck'); ck.save(target,{'params':params,'optimizer':opt}); restored=ck.restore(target); r2,_=episode(restored['params'],p,jax.random.key(1)); assert r2==r
print('Metal policy + RL + checkpoint smoke passed')
