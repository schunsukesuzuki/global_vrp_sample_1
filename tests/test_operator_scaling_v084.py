import numpy as np
import pytest
from app import operator_scaling_v084 as s
from app import operator_experiment as ex
from test_selector_v076 import rows

def test_spectrum_rank_one():
    a=np.arange(1.,7.)
    q=s.spectrum(np.column_stack([a,2*a,np.ones_like(a)]),True)
    assert q['columns']==2
    assert q['participation_ratio']==pytest.approx(1)
    assert q['pc1_fraction']==pytest.approx(1)

def test_zero_spectrum():
    q=s.spectrum(np.ones((5,3)),True)
    assert q['participation_ratio']==0

def test_sparse_target_spectrum_excludes_held():
    rs=rows()[:5];a=s.target_spectra(rs,ex.SPARSE)
    for r in rs:
        for m in r['measurements']['3'].values():m['unserved_count']=999
    assert s.target_spectra(rs,ex.SPARSE)==a

def test_paired_group_equal_weight():
    a=[{'case_id':c,'group_id':g,'normalized_mae':v} for c,g,v in [('a','x',.1),('b','x',.3),('c','y',.5)]]
    b=[r|{'normalized_mae':0.} for r in a]
    assert s.compare(a,b)['group_mean_delta']==pytest.approx(.35)
    with pytest.raises(ValueError,match='paired inventory'):s.compare(a,b[:-1])

def test_repeated_eval_mean_not_pooled():
    m=s.mean_metrics([{'cases':27,'groups':27,'group_mean_mae':.1},{'cases':27,'groups':27,'group_mean_mae':.3}])
    assert m=={'group_mean_mae':pytest.approx(.2)}

def test_plan_rejects_wrong_role():
    p={'rows':[{'case_id':'a','v3_role':'new_evaluation','v3_group_id':'a'}]}
    with pytest.raises(ValueError,match='group/role'):
        s.validate_plan(p,{'a':{'group_id':'a','v3_role':'new_train'}})

def test_cost_budget_selection():
    r=rows()[0]
    caps={a:0 for a in s.pf.ARMS};a=s.pf.ARMS[0];caps[a]=s.v80.CAP
    m=r['measurements']['4'][a]
    assert s.costs(r,caps)=={'evaluations':m['evaluations'],'algorithm_seconds':m['algorithm_seconds']}
