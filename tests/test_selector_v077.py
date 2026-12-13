import numpy as np
import pytest
from app import selector_dependence as d, selector_calibration as cal, algorithm_selector as sel, portfolio as pf
from test_selector_v076 import rows


def test_trajectory_permutation():
    rng=np.random.default_rng(1); obj={k:rng.integers(0,100,(128,2)) for k in d.KEYS}
    joint=d.couple(obj,{'loadings':[.9]*4},42)
    for a in pf.ARMS:
        def trajectories(v):return sorted(map(tuple,np.column_stack([v[a,u] for u in sel.LEVELS])))
        assert trajectories(obj)==trajectories(joint)
    assert all(np.array_equal(joint[k],d.couple(obj,{'loadings':[.9]*4},42)[k]) for k in obj)


def test_coupling_induces_dependence():
    rng=np.random.default_rng(2); obj={k:rng.normal(size=(1024,1)) for k in d.KEYS}
    joint=d.couple(obj,{'loadings':[.95]*4},42)
    def rho(v):return np.corrcoef([np.mean([v[a,u][:,0] for u in sel.LEVELS],0) for a in pf.ARMS])[0,1]
    assert rho(joint)>.7 and abs(rho(obj))<.15


def test_baseline_decision_parity():
    r=rows(); model=sel.fit(r[:10],100); row=r[10]; obj,_,dist=d.draws(model,row,42)
    a=d.decision(model,row,obj,dist); b=sel.choose(model,row['features'],row['stops'],row['vehicles'],d.seed_for(42,row['case_id']))
    for k in ('selected_caps','proposed_caps','reason','proposed_p_win','proposed_p_loss'):assert a[k]==b[k]


def test_factor_leakage_and_psd():
    r=rows(); model=sel.fit(r[:10],100)
    with pytest.raises(ValueError,match='leakage'):d.fit_factor(model,r[:5],42)
    f=d.fit_factor(model,r[10:],42); c=np.array(f['latent_correlation']); assert np.allclose(np.diag(c),1) and np.linalg.eigvalsh(c).min()>0


def test_exact_scores_perfect_prediction():
    row=rows()[0]; obj={k:np.repeat([[row['measurements'][str(k[1])][k[0]]['unserved_count'],1]],32,axis=0) for k in d.KEYS}
    s=d.score_joint(obj,row); assert abs(s['energy'])<1e-7 and s['variogram']==0 and s['covered']==16 and s['simultaneous']


def test_experiment_splits_and_marginals(monkeypatch):
    monkeypatch.setattr(sel,'DRAWS',64); r=rows(); report=d.experiment(r,100)
    ids={x['case_id'] for x in r}; test=[]
    for f in report['folds']:
        a,b,c=map(set,(f['fit_ids'],f['factor']['ids'],f['test_ids'])); assert a|b|c==ids and not (a&b or a&c or b&c);test+=f['test_ids']
    assert len(test)==len(set(test))==20
    for r in report['cases']:
        a,b=(r[k]['scores'] for k in ('independent','correlated')); assert a['covered']==b['covered'] and a['simultaneous']==b['simultaneous'] and a['width']==b['width']
    bad=rows();bad[0]['split']='na_validation'
    with pytest.raises(ValueError,match='NA Train'):d.experiment(bad,100)
