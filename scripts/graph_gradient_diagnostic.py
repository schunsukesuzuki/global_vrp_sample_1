#!/usr/bin/env python3
"""Read-only diagnostic for Global Logistics Scientific Harness v0.7.1.1.
Run from project root with .venv-mlx-graph/bin/python /path/to/this.py.
No source, checkpoint, or dataset changes; temporary files only.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT))
TARGET = 'Dense_1/bias'
HS = (1e-2, 3e-3, 1e-3)


def child(backend, directory):
    from worker import graph_weights as gw
    if backend == 'jax':
        from scripts.graph_jax_reference import reference
        reference(directory)
    host_p = gw.load(directory / 'initial.npz')
    with np.load(directory / 'inputs.npz', allow_pickle=False) as f:
        host_x = [f[f'a{i}'].copy() for i in range(5)]
    if backend == 'jax':
        import jax
        import jax.numpy as xp
        from worker import neural_ranker as nr
        assert jax.default_backend() == 'cpu'
        p = gw.unflatten(host_p)
        p = jax.tree_util.tree_map(xp.asarray, p)
        x = [xp.asarray(a) for a in host_x]
        forward = nr.logits
        eager = nr.model.apply
        grad = jax.grad
        softplus = jax.nn.softplus
        sigmoid = jax.nn.sigmoid
        flatten = gw.flatten
        stop = jax.lax.stop_gradient
        device = str(jax.devices())
        def convert(a):
            return jax.tree_util.tree_map(xp.asarray, gw.unflatten(a))
    else:
        import mlx.core as xp
        from worker import mlx_ranker as nr
        if backend == 'mlx-gpu':
            nr.require_gpu()
        else:
            xp.set_default_device(xp.cpu)
        device = str(xp.default_device())
        p = nr.to_device(host_p)
        x = [xp.array(a) for a in host_x]
        forward = eager = nr.forward
        grad = xp.grad
        softplus = lambda a: xp.logaddexp(xp.zeros((), dtype=xp.float32), a)
        sigmoid = xp.sigmoid
        flatten = nr.to_host
        stop = xp.stop_gradient
        convert = nr.to_device
    v, k, e, kn, en = x
    def pos(p): return forward(p, v, k, e)
    def neg(p): return forward(p, v, kn, en)
    def loss(p): return xp.mean(softplus(neg(p)-pos(p)))
    def losses(p): return softplus(neg(p)-pos(p))
    def as_np(a):
        if backend != 'jax': xp.eval(a)
        return np.asarray(a).copy()
    def scalar(a): return float(as_np(a))
    pos0, neg0 = pos(p), neg(p)
    w = stop(sigmoid(neg0-pos0)/len(host_x[0]))
    g = flatten(grad(loss)(p))
    gp = flatten(grad(lambda q: -xp.sum(w*pos(q)))(p))
    gn = flatten(grad(lambda q: xp.sum(w*neg(q)))(p))
    out = {'pos':as_np(pos0), 'neg':as_np(neg0), 'losses':as_np(losses(p)),
           'loss':as_np(loss(p)), 'weight':as_np(w)}
    for name, tree in [('grad',g),('posgrad',gp),('neggrad',gn)]:
        out.update({name+'/'+key:val for key,val in tree.items()})
    if backend == 'jax':
        def eager_loss(q):
            return xp.mean(softplus(eager(q,v,kn,en)-eager(q,v,k,e)))
        out.update({'eagergrad/'+key:val for key,val in flatten(grad(eager_loss)(p)).items()})
    # Fixed coordinates in the target tensor (including the reported mismatches).
    idx = np.arange(min(8, host_p[TARGET].size), dtype=int)
    fd = np.empty((len(idx), len(HS)), dtype=np.float64)
    for i, j in enumerate(idx):
        for z, h in enumerate(HS):
            plus = {**host_p, TARGET:host_p[TARGET].copy()}
            minus = {**host_p, TARGET:host_p[TARGET].copy()}
            plus[TARGET][j] += h
            minus[TARGET][j] -= h
            denom = float(plus[TARGET][j])-float(minus[TARGET][j])
            fd[i,z] = (scalar(loss(convert(plus)))-scalar(loss(convert(minus))))/denom
    out['fd'] = fd
    out['idx'] = idx
    np.savez(directory / (backend+'.npz'), **out)
    print(f'{backend}: {device}; diagnostic complete', flush=True)


def compare(ref, other, name):
    print('\n=== JAX CPU vs '+name+' ===')
    for k in ('pos','neg','losses','loss','weight'):
        a,b=ref[k],other[k]
        print(f'{k:12} max_abs={np.max(np.abs(a-b)):.8g} pass={np.allclose(a,b,rtol=.02,atol=.0002)}')
    for group in ('grad','posgrad','neggrad'):
        rows=[]
        for key in ref.files:
            if key.startswith(group+'/'):
                a,b=ref[key],other[key]
                bad=np.count_nonzero(~np.isclose(a,b,rtol=.02,atol=.0002))
                rows.append((bad, float(np.max(np.abs(a-b))),key,a.size))
        print(f'{group}: {sum(r[0]>0 for r in rows)}/{len(rows)} tensors differ')
        for bad,err,key,n in sorted(rows,key=lambda r:(r[0]>0,r[1]),reverse=True)[:5]:
            print(f'  {key}: {bad}/{n} max_abs={err:.8g}')
    for a,label in ((ref,'jax'),(other,name)):
        keys=[k[5:] for k in a.files if k.startswith('grad/')]
        err=max(float(np.max(np.abs(a['grad/'+k]-a['posgrad/'+k]-a['neggrad/'+k]))) for k in keys)
        print(f'{label}: full gradient vs separate branch sum max_abs={err:.8g}')
    print('Finite differences: central difference at h=0.01, 0.003, 0.001')
    print('idx | JAX autodiff | JAX FD (3) | '+name+' autodiff | '+name+' FD (3)')
    for row,j in enumerate(ref['idx']):
        j=int(j)
        print(f'{j:3} | {ref["grad/"+TARGET][j]:+.8f} | '+', '.join(f'{x:+.8f}' for x in ref['fd'][row])+' | '+f'{other["grad/"+TARGET][j]:+.8f} | '+', '.join(f'{x:+.8f}' for x in other['fd'][row]))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--child',choices=('jax','mlx-cpu','mlx-gpu'))
    parser.add_argument('--directory',type=Path)
    parser.add_argument('--devices',choices=('cpu','gpu','both'),default='both')
    args=parser.parse_args()
    if args.child:
        child(args.child,args.directory)
        return
    if not (ROOT/'worker'/'mlx_ranker.py').exists():
        raise SystemExit('Run this script from the v0.7.1.1 project root.')
    script=str(Path(__file__).resolve())
    jax_python=os.getenv('GRAPH_JAX_PYTHON',str(ROOT/'.venv-metal/bin/python'))
    with tempfile.TemporaryDirectory(prefix='graph_grad_') as d:
        directory=Path(d)
        def run(b,python,env):
            subprocess.run([python,script,'--child',b,'--directory',d],env=env,cwd=ROOT,check=True)
        run('jax',jax_python,{**os.environ,'JAX_PLATFORMS':'cpu'})
        devices=['mlx-cpu','mlx-gpu'] if args.devices=='both' else ['mlx-'+args.devices]
        with np.load(directory/'jax.npz',allow_pickle=False) as ref:
            eager_err=max(float(np.max(np.abs(ref[k]-ref['eagergrad/'+k[5:]]))) for k in ref.files if k.startswith('grad/'))
            print(f'JAX JIT vs eager gradient max_abs={eager_err:.8g}',flush=True)
            with np.load(directory/'reference.npz',allow_pickle=False) as original:
                repeat_err=max(float(np.max(np.abs(ref[k]-original[k]))) for k in ref.files if k.startswith('grad/'))
                print(f'JAX original smoke vs new gradient max_abs={repeat_err:.8g}',flush=True)
            for b in devices:
                run(b,sys.executable,os.environ.copy())
                with np.load(directory/(b+'.npz'),allow_pickle=False) as other:
                    compare(ref,other,b)
    print('\nDiagnostic only; no training checkpoint or source file modified.')

if __name__=='__main__':main()
