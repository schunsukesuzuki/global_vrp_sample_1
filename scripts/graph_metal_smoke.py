"""Run the same actual graph workload in isolated CPU and MPS processes.
No fallback: subprocess failure or numerical disagreement is a failing preflight.
"""
import os, sys, tempfile, subprocess
from pathlib import Path
import numpy as np

def workload(path):
    import jax
    import orbax.checkpoint as ocp
    from worker import neural_ranker as nr
    from app import neural_features as nf, objective_controls as oc, fleet_or
    import random
    expected=os.environ['JAX_PLATFORMS'];actual=jax.default_backend()
    assert expected==actual,(expected,actual)
    p=oc.fixtures()[0];ds,cs=fleet_or.supported(p);f=nf.Features(p,ds,cs)
    ex=nf.teacher_examples(f,fleet_or.solve(p,1.,42),random.Random(42))
    params,opt,hist=nr.train(ex,3,42)
    v,k,e=f.pairs(0,[0,1]);original=[x.copy() for x in (v,k,e)]
    pred=nr.Predictor(params);a=pred(v,k,e);b=pred(v,k,e)
    for x,y in zip((v,k,e),original):np.testing.assert_array_equal(x,y)
    np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-5)
    assert all(x.device.platform==actual for x in jax.tree_util.tree_leaves(pred.params))
    with tempfile.TemporaryDirectory() as d:
        ck=ocp.PyTreeCheckpointer();target=str(Path(d)/'ck');ck.save(target,{'params':params,'optimizer':opt});restored=ck.restore(target)
        np.testing.assert_allclose(a,nr.Predictor(restored['params'])(v,k,e),rtol=1e-5,atol=1e-5)
    np.savez(path,logits=a,loss=np.asarray([x['loss'] for x in hist]),**{f'p{i}':np.asarray(x) for i,x in enumerate(jax.tree_util.tree_leaves(params))})
    print(f'{actual}: graph train / inference / checkpoint PASS; {jax.devices()}',flush=True)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--child':workload(sys.argv[2])
    else:
        with tempfile.TemporaryDirectory() as d:
            for backend in ('cpu','mps'):
                env={**os.environ,'JAX_PLATFORMS':backend,'JAX_METALLIB_GEMM_TRUE_F32':'1'}
                subprocess.run([sys.executable,'-m','scripts.graph_metal_smoke','--child',str(Path(d)/backend)],env=env,check=True)
            with np.load(Path(d)/'cpu.npz') as a,np.load(Path(d)/'mps.npz') as b:
                assert set(a.files)==set(b.files)
                for k in a.files:
                    np.testing.assert_allclose(a[k],b[k],rtol=2e-2,atol=2e-3,err_msg=k)
            print('CPU/MPS numerical parity PASS (rtol=0.02, atol=0.002)')
