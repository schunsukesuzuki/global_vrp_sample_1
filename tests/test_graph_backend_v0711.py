import numpy as np
import pytest
from worker import graph_weights as gw,graph_backend as gb

def weights(reverse=False):
    dims=gw.shapes();h,o=('Dense_1','Dense_0') if reverse else ('Dense_0','Dense_1')
    dims.update({h+'/kernel':(320,64),h+'/bias':(64,),o+'/kernel':(64,1),o+'/bias':(1,)})
    return {k:np.zeros(v,np.float32) for k,v in dims.items()}

@pytest.mark.parametrize('reverse',[True,False])
def test_portable_flax_layout(tmp_path,reverse):
    p=weights(reverse);path=tmp_path/'params.npz';gw.save(path,p);q=gw.load(path)
    assert gw.validate(q)[0]==('Dense_1' if reverse else 'Dense_0')
    for k,v in p.items():np.testing.assert_array_equal(gw.flatten(gw.unflatten(q))[k],v)

def test_invalid_portable_weights():
    p=weights();p['q0/kernel'][0,0]=np.nan
    with pytest.raises(ValueError,match='invalid weight'):gw.validate(p)

def test_no_fallback_or_wrong_checkpoint(monkeypatch,tmp_path):
    monkeypatch.setenv('GRAPH_BACKEND','mps')
    with pytest.raises(ValueError):gb.selected()
    monkeypatch.setenv('GRAPH_BACKEND','mlx')
    with pytest.raises(ValueError,match='incompatible'):gb.load(tmp_path,'orbax-v1')
    monkeypatch.setenv('GRAPH_BACKEND','jax-cpu')
    with pytest.raises(ValueError,match='incompatible'):gb.load(tmp_path,'mlx-npz-v1')

def test_mlx_gpu_forward_and_update(tmp_path):
    mx=pytest.importorskip('mlx.core')
    if not (mx.is_available(mx.gpu) if hasattr(mx,'is_available') else mx.metal.is_available()):pytest.skip('Metal GPU required')
    from worker import mlx_ranker as nr
    from app.neural_features import VDIM,KDIM,EDIM
    nr.require_gpu();p=nr.to_device(weights());v,k,e=(mx.ones((2,d),dtype=mx.float32) for d in (VDIM,KDIM,EDIM))
    l,g=nr.loss_grad(p,v,k,e,k,e);p,s=nr.adam(p,g,nr.init_adam(p));mx.eval(l,*p.values());np.testing.assert_allclose(l.item(),np.log(2),atol=1e-6)
    nr.save_checkpoint(tmp_path/'checkpoint',p,s);q=nr.load_checkpoint(tmp_path/'checkpoint');assert nr.Predictor(q)(np.ones((2,VDIM),np.float32),np.ones((2,KDIM),np.float32),np.ones((2,EDIM),np.float32)).shape==(2,)
