"""Fail-closed parity on identical inputs and Flax initial weights, then MLX checkpoint replay."""
import os,subprocess,tempfile,sys
from pathlib import Path
import numpy as np

def check_gelu(mx, fn):
    # Nonzero inputs and analytic derivative, independent of either AD engine.
    x=np.linspace(-4,4,129,dtype=np.float32)
    xd=x.astype(np.float64);c=np.sqrt(2/np.pi)
    t=np.tanh(c*(xd+0.044715*xd**3))
    expected=.5*(1+t)+.5*xd*(1-t*t)*c*(1+3*.044715*xd**2)
    a=mx.array(x);y=fn(a);g=mx.grad(lambda z:mx.sum(fn(z)))(a);mx.eval(y,g)
    np.testing.assert_allclose(np.asarray(y),.5*xd*(1+t),rtol=1e-5,atol=2e-6)
    np.testing.assert_allclose(np.asarray(g),expected,rtol=1e-5,atol=2e-6)
    print('GELU analytical gradient PASS; max_abs=',np.max(np.abs(np.asarray(g)-expected)),flush=True)

def run():
    import mlx.core as mx
    from worker import mlx_ranker as nr,graph_weights as gw
    device=nr.require_gpu();print('MLX GPU:',device,flush=True)
    check_gelu(mx,nr.gelu)
    python=os.environ.get('GRAPH_JAX_PYTHON',str(Path(__file__).resolve().parents[1]/'.venv-metal/bin/python'))
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);subprocess.run([python,'-m','scripts.graph_jax_reference','reference',str(d)],env={**os.environ,'JAX_PLATFORMS':'cpu'},check=True)
        p=nr.to_device(gw.load(d/'initial.npz'))
        with np.load(d/'inputs.npz',allow_pickle=False) as f:host=[f[f'a{i}'] for i in range(5)]
        original=[a.copy() for a in host];v,k,e,kn,en=map(mx.array,host)
        l,g=nr.loss_grad(p,v,k,e,kn,en);a=nr.forward(p,v,k,e);mx.eval(l,a,*g.values());out={'logits':np.asarray(a),'loss':np.asarray(l),**{'grad/'+key:a for key,a in nr.to_host(g).items()}}
        state=nr.init_adam(p)
        for i in range(3):
            l,g=nr.loss_grad(p,v,k,e,kn,en);p,state=nr.adam(p,g,state);mx.eval(l,*p.values(),*state[1].values(),*state[2].values());out[f'loss{i}']=np.asarray(l)
        out.update({'updated/'+key:a for key,a in nr.to_host(p).items()});a=nr.forward(p,v,k,e);mx.eval(a);out['updated_logits']=np.asarray(a)
        with np.load(d/'reference.npz',allow_pickle=False) as f:
            assert set(f.files)==set(out)
            for key in f.files:
                if not np.isfinite(out[key]).all():raise ValueError('nonfinite '+key)
                # Float32 backend rounding, Adam near-zero-gradient sensitivity.
                np.testing.assert_allclose(out[key],f[key],rtol=2e-2,atol=3e-4 if key.startswith('updated/') else 2e-4,err_msg=key)
        nr.save_checkpoint(d/'checkpoint',p,state);restored=nr.load_checkpoint(d/'checkpoint');pred=nr.Predictor(p);after=nr.Predictor(restored)
        np.testing.assert_allclose(pred(*host[:3]),after(*host[:3]),rtol=1e-6,atol=1e-6)
        for x,y in zip(host,original):np.testing.assert_array_equal(x,y)
        print('MLX GPU / JAX CPU shared-weight parity PASS (logits, loss, gradients, 3 Adam updates, checkpoint replay)',flush=True)
if __name__=='__main__':run()
