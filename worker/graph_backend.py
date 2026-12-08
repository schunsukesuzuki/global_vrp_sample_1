"""Explicit runtime selection. Never silently fall back to another backend."""
import os
from pathlib import Path
from importlib.metadata import version

def selected():
    b=os.getenv('GRAPH_BACKEND','jax-cpu')
    if b not in ('mlx','jax-cpu'):raise ValueError('GRAPH_BACKEND must be mlx or jax-cpu')
    return b

def info():
    b=selected()
    if b=='mlx':
        from worker import mlx_ranker as nr
        import mlx.core as mx
        device=nr.require_gpu()
        return {'backend':'mlx-gpu','devices':[device],'mlx_version':version('mlx'),'checkpoint_format':'mlx-npz-v1'}
    import jax,flax,optax
    if jax.default_backend()!='cpu':raise RuntimeError('JAX reference requires explicit CPU')
    return {'backend':'cpu','devices':[str(x) for x in jax.devices()],'jax_version':jax.__version__,'flax_version':flax.__version__,'optax_version':optax.__version__,'checkpoint_format':'orbax-v1'}

def ranker():
    if selected()=='mlx':from worker import mlx_ranker as nr
    else:from worker import neural_ranker as nr
    return nr

def save(path,p,state):
    if selected()=='mlx':ranker().save_checkpoint(Path(path),p,state)
    else:
        import orbax.checkpoint as ocp
        ocp.PyTreeCheckpointer().save(str(Path(path).resolve()),{'params':p,'optimizer':state})

def load(path,format):
    expected='mlx-npz-v1' if selected()=='mlx' else 'orbax-v1'
    if format!=expected:raise ValueError(f'checkpoint format {format} incompatible with active {expected}; train on this backend')
    if selected()=='mlx':return ranker().load_checkpoint(Path(path))
    import orbax.checkpoint as ocp
    return ocp.PyTreeCheckpointer().restore(str(Path(path).resolve()))['params']
