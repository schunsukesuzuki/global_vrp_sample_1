import ast
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]

def test_native_gelu_binding():
    tree=ast.parse((ROOT/'worker/mlx_ranker.py').read_text())
    bindings=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='gelu' for t in n.targets)]
    assert len(bindings)==1 and ast.unparse(bindings[0].value)=='nn.gelu_approx'
    assert not any(isinstance(n,ast.FunctionDef) and n.name=='gelu' for n in tree.body)

@pytest.mark.parametrize('device',['cpu','gpu'])
def test_analytic_gelu_gradient(device):
    mx=pytest.importorskip('mlx.core')
    from worker import mlx_ranker as nr
    from scripts.graph_mlx_smoke import check_gelu
    if device=='gpu' and not (mx.is_available(mx.gpu) if hasattr(mx,'is_available') else mx.metal.is_available()):pytest.skip('Metal GPU required')
    old=mx.default_device()
    try:
        mx.set_default_device(getattr(mx,device));check_gelu(mx,nr.gelu)
    finally:mx.set_default_device(old)
