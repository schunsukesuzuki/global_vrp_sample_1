import numpy as np
import pytest
from app import rollout_teacher as rt, fleet_or, objective_eval as ev, objective_controls as oc
from app.local_search import Budget, Exhausted
from worker import neural_experiment as ne


def test_future_coverage_overrides_cheapest_vehicle():
    p=rt.coverage_fixture();ds,cs=fleet_or.supported(p);k=rt.Kernel(p,ds,cs,Budget('evaluations',1000),42);s=k.empty()
    ex,audit=k.labels(s,0,[1],[0,1]);assert len(ex)==1 and audit['preferences']==[[1,0]]
    a,b=audit['branches'];assert a['initial_delta']<b['initial_delta']
    assert a['vector']==[1,2] and b['vector']==[0,20]
    for r in audit['branches']:assert ev.score(p,r['solution'])['vector']==r['vector']
    assert s.routes==[[],[]] and s.loads==[{},{}] and s.costs==[0,0]
    v,kp,ep,kn,en=ex[0];features=k.f.pairs(0,[1,0],s.loads,s.routes,s.costs)
    np.testing.assert_array_equal(kp,features[1][0]);np.testing.assert_array_equal(kn,features[1][1])


def test_exact_ties_ignored():
    p=oc.fixtures()[0];ds,cs=fleet_or.supported(p);k=rt.Kernel(p,ds,cs,Budget('evaluations',1000),42)
    ex,a=k.labels(k.empty(),0,[],[0,1]);assert not ex and len(a['branches'])==2


def test_no_partial_comparison_under_budget():
    p=rt.coverage_fixture();ds,cs=fleet_or.supported(p)
    ex,a=rt.collect(p,ds,cs,42,cap=1);assert not ex and not a['states'] and a['discarded_incomplete_states']==1 and a['evaluations']==1
    assert a['stop_reason']=='evaluation_limit'


def test_rollout_reproducible_and_replays():
    for p in oc.fixtures()+[rt.coverage_fixture()]:
        ds,cs=fleet_or.supported(p);a,ra=rt.collect(p,ds,cs,42);b,rb=rt.collect(p,ds,cs,42)
        ra.pop('seconds');rb.pop('seconds');assert ra==rb and len(a)==len(b)
        for x,y in zip(a,b):
            for xx,yy in zip(x,y):np.testing.assert_array_equal(xx,yy)
        for state in ra['states']:
            assert len(state['suffix'])<=rt.HORIZON and len(state['sampled_vehicles'])<=rt.CANDIDATES
            for branch in state['branches']:assert ev.score(p,branch['solution'])['vector']==branch['vector']
            scores={r['vehicle']:tuple(r['vector']) for r in state['branches']}
            for pos,neg in state['preferences']:assert scores[pos]<scores[neg]


def test_four_arm_same_kernel(tmp_path):
    p=rt.coverage_fixture();zero=lambda v,k,e:np.zeros(len(v))
    r=ne.compare_case(p,tmp_path,'evaluations',10000,42,1,zero,0,imitation=zero)
    assert r['status']=='VERIFIED' and len(r['arms'])==4
    assert r['comparisons']['imitation_topk']=='TIED'
    assert r['arms']['imitation_topk']['evaluations']==r['arms']['neural_topk']['evaluations']
    assert ne.summarize([r])['neural_vs']['imitation_topk']=={'TIED':1}


def test_rollout_split_only():
    m={'rows':[{'case_id':s,'split':s,'disposition':'INCLUDED','stops':1} for s in ('na_train','na_validation','eu_holdout')]}
    assert [r['case_id'] for r in ne.rows_for(m,'rollout_train')]==['na_train']
    assert [r['case_id'] for r in ne.rows_for(m,'rollout_validation')]==['na_validation']


def test_controlled_pipeline_stub_backend(tmp_path,monkeypatch):
    from worker import graph_backend as gb
    from app import dataset_profile as dp
    class Ranker:
        def warm(self):pass
        def __call__(self,v,k,e):return np.zeros(len(v))
    # Mock only the backend; real collection, oracle, replay and journal run.
    import types
    nr=types.SimpleNamespace(__file__=__file__,train=lambda ex,steps,seed: ({},{},[{'step':1,'loss':0.69}]),Predictor=lambda p:Ranker())
    monkeypatch.setattr(gb,'info',lambda:{'backend':'cpu','checkpoint_format':'orbax-v1'})
    monkeypatch.setattr(gb,'ranker',lambda:nr)
    def save(path,p,opt):path.mkdir();(path/'stub').write_text('mock')
    monkeypatch.setattr(gb,'save',save)
    ne.run(tmp_path,'aabbcc112233','rollout_controlled','evaluations',10000,42,4,30)
    d=ne.folder(tmp_path,'aabbcc112233');status=dp.read(d/'status.json')
    assert status['phase']=='complete',status
    assert dp.read(d/'rollout_labels/coverage_trap.json')['pairs']>0
    assert status['summary']['oracle_gate_pass']


def test_rollout_train_and_eval_with_parent(tmp_path,monkeypatch):
    from worker import graph_backend as gb
    from app import dataset_profile as dp, objective_experiment as oe
    import types
    p=rt.coverage_fixture();train={'case_id':'train-case','split':'na_train','disposition':'INCLUDED','stops':2,'artifact_sha256':'a'};val={'case_id':'val-case','split':'na_validation','disposition':'INCLUDED','stops':2,'artifact_sha256':'b'}
    m={'rows':[train,val],'manifest_sha256_self':'frozen'}
    monkeypatch.setattr(oe,'frozen_checked',lambda root:m)
    monkeypatch.setattr(ne,'load',lambda root,manifest,row:(p,row['artifact_sha256']))
    class Ranker:
        def warm(self):pass
        def __call__(self,v,k,e):return np.zeros(len(v))
    nr=types.SimpleNamespace(__file__=__file__,train=lambda ex,steps,seed: ({},{},[{'step':1,'loss':0.69}]),Predictor=lambda p:Ranker())
    monkeypatch.setattr(gb,'info',lambda:{'backend':'cpu','checkpoint_format':'orbax-v1'})
    monkeypatch.setattr(gb,'selected',lambda:'jax-cpu');monkeypatch.setattr(gb,'ranker',lambda:nr);monkeypatch.setattr(gb,'load',lambda p,fmt:{})
    def save(path,p,opt):path.mkdir();(path/'stub').write_text('mock')
    monkeypatch.setattr(gb,'save',save)
    parent='123456789abc';d=ne.folder(tmp_path,parent);d.mkdir(parents=True);save(d/'checkpoint',{},{});dp.atomic(d/'status.json',{'phase':'complete','config':{'scope':'train','version':'0.7.1.2'}})
    dp.atomic(d/'model_manifest.json',{'protocol':ne.PROTOCOL,'feature_version':ne.nf.FEATURE_VERSION,'manifest_sha256':'frozen','train_ids':['train-case'],'checkpoint_hashes':ne.hash_tree(d/'checkpoint'),'seed':42,'steps':30,'checkpoint_format':'orbax-v1'})
    rid='aabbcc112233';ne.run(tmp_path,rid,'rollout_train','evaluations',10000,42,4,30,parent)
    rd=ne.folder(tmp_path,rid);status=dp.read(rd/'status.json');assert status['phase']=='complete',status
    assert dp.read(rd/'model_manifest.json')['imitation_run_id']==parent
    eid='aabbcc112234';ne.run(tmp_path,eid,'rollout_validation','evaluations',10000,42,4,30,rid)
    s=dp.read(ne.folder(tmp_path,eid)/'status.json');assert s['phase']=='complete',s
    assert s['summary']['neural_vs']['imitation_topk']=={'TIED':1}
    pid='aabbcc112235';ne.run(tmp_path,pid,'portfolio_validation','evaluations',10000,42,4,30,rid)
    pstatus=dp.read(ne.folder(tmp_path,pid)/'status.json');assert pstatus['phase']=='complete',pstatus
    assert pstatus['summary']['portfolio']['portfolio_shared']['total_cap']==10000
    assert pstatus['summary']['portfolio']['portfolio_full']['total_cap']==40000
    assert pstatus['results'][0]['portfolio_shared']['status']=='VERIFIED'
    # Tampered teacher audit must invalidate the rollout model.
    (rd/'rollout_labels/train-case.json').write_text('{}')
    with pytest.raises(ValueError,match='rollout evidence hash'):ne.model_load(tmp_path,rid,m,rollout=True)
