import json
import zipfile
from app import journal, harness
from app.problem import demo, construct, verify


def fake_solve(p,seconds,seed,initial=None):
    r=initial or construct(p,seed=seed)
    return verify(p,r)|{'elapsed':.001,'routes':r}


def setup_run(tmp_path,monkeypatch):
    def fixture(region,seed):
        p=demo(region,seed,4);p['provenance']={'test_fixture':True};return p
    data={'splits':{'train':[fixture('NA',1)],'validation':[fixture('NA',2)],'holdout':[fixture('EU',3)]}}
    monkeypatch.setattr(harness,'ROOT',tmp_path)
    monkeypatch.setattr(harness,'audit_dataset',lambda *a,**kw: {'status':'PASS_NECESSARY_CHECKS','cases':[],'note':'Gate stub for orchestration-only test'})
    monkeypatch.setattr(harness,'load_real_splits',lambda root:data)
    monkeypatch.setattr(harness,'solve',fake_solve)
    return data


def test_seed_idempotent_and_persistent(tmp_path):
    journal.initialize(tmp_path); first=journal.events(tmp_path)
    journal.initialize(tmp_path); assert journal.events(tmp_path)==first
    assert {'0.1','0.2','0.3.0','0.4.0','0.4.1','0.4.2','0.4.3','0.5.0','0.6.0','0.6.1','0.7.1.2','0.7.2','0.7.3',journal.VERSION}=={r['version'] for r in first}
    assert all(r['origin']=='retrospective_import' for r in first if r['version'] in ('0.1','0.2'))
    assert (tmp_path/'development_history.sqlite3').exists()
    assert len([r for r in first if r['kind']=='iteration_decision'])==6


def test_live_loop_history(tmp_path,monkeypatch):
    setup_run(tmp_path,monkeypatch)
    rid='abcdef012345'
    cfg=harness.config(rid,'demo',1,1,0,42,hypothesis='Try a warm start',parent_run_id='cbe405a66054')
    harness.run(cfg)
    rows=journal.events(tmp_path,rid); assert rows[0]['kind']=='run_started'; assert rows[-1]['kind']=='run_finished'
    assert rows[0]['payload']['config']['parent_run_id']=='cbe405a66054'
    for i in (0,1):
        r=[x for x in rows if x['iteration']==i]; kinds=[x['kind'] for x in r]
        assert kinds==['iteration_started','candidate_frozen','case_started','case_finished','gate_decided','iteration_decision']
        summary=r[-1]['payload']; assert summary['human_review']=='pending'; assert summary['artifacts']['algorithm.diff']
        assert json.loads((tmp_path/rid/f'iteration_{i:03}'/'loop_summary.json').read_text())==summary
    assert rows[-1]['payload']['vs_or_baseline']['delta_seconds']==0
    assert 'Try a warm start' in journal.markdown(rows)
    assert len(journal.jsonl(rows).splitlines())==len(rows)


def test_failed_candidate_and_agent_feedback(tmp_path,monkeypatch):
    data=setup_run(tmp_path,monkeypatch)
    for k in ['ALLOW_PUBLIC_E2B','ALLOW_ROUTIFIC_E2B','E2B_API_KEY']: monkeypatch.setenv(k,'1')
    monkeypatch.setattr(harness,'native',lambda path,payload: {'backend':'test'} if path=='/train' else {'backend':'test','candidates':[construct(payload['problem'])]})
    prompts=[]
    def chat(prompt,image=None):
        prompts.append(prompt)
        return {'model':'test','text':'not valid json' if prompt.startswith('Return ONLY') else 'Review advice; test next.'}
    monkeypatch.setattr(harness,'chat',chat)
    rid='abcdef012346'; harness.run(harness.config(rid,'agent',1,1,2,42))
    rows=journal.events(tmp_path,rid)
    for i in (3,4):
        subset=[r for r in rows if r['iteration']==i]
        assert [r['kind'] for r in subset]==['iteration_started','proposal_requested','proposal_received','iteration_error','iteration_decision']
        assert not subset[-1]['payload']['decision']['accepted']
        assert subset[-1]['payload']['incumbent_after']['method']=='or'
    pp=[p for p in prompts if p.startswith('Return ONLY')]
    assert len(pp)==2 and 'Investigate failed gate' in pp[1]
    assert all(data['splits']['holdout'][0]['id'] not in p for p in pp)
    assert rows[-1]['kind']=='run_finished'


def test_run_failure(tmp_path,monkeypatch):
    monkeypatch.setattr(harness,'ROOT',tmp_path)
    monkeypatch.setattr(harness,'audit_dataset',lambda *a,**kw: {'status':'PASS_NECESSARY_CHECKS','cases':[],'note':'Gate stub for orchestration-only test'})
    def fail(_): raise ValueError('missing dataset')
    monkeypatch.setattr(harness,'load_real_splits',fail)
    rid='abcdef012347';harness.run(harness.config(rid,'demo',1,1,0,42))
    assert journal.events(tmp_path,rid)[-1]['kind']=='run_failed'
    assert json.loads((tmp_path/rid/'status.json').read_text())['phase']=='failed'


def test_interrupted(tmp_path):
    rid='abcdef012348';folder=tmp_path/rid;folder.mkdir()
    (folder/'status.json').write_text(json.dumps({'phase':'iteration 2','done':False,'config':{'app_version':journal.VERSION}}))
    journal.recover_interrupted(tmp_path);journal.recover_interrupted(tmp_path)
    assert len(journal.events(tmp_path,rid))==1
    assert json.loads((folder/'status.json').read_text())['phase']=='interrupted'


def test_review_append_and_exports(tmp_path,monkeypatch):
    from app import main
    from fastapi.testclient import TestClient
    monkeypatch.setattr(main,'ROOT',tmp_path)
    with TestClient(main.app) as client:
        rows=client.get('/journal').json()['events']; target=next(r for r in rows if r['kind']=='iteration_decision')
        payload={'event_seq':target['seq'],'reviewer':'tester','verdict':'revise','rationale':'Require feasibility audit','next_hypothesis':'Check original capacity'}
        assert client.post('/journal/reviews',json=payload).status_code==201
        after=client.get('/journal').json()['events']; assert after[:-1]==rows
        assert after[-1]['payload']['scientific_gate_unchanged'] is True
        assert after[-1]['origin']=='human'
        assert client.post('/journal/reviews',json=payload|{'event_seq':999999}).status_code==404
        assert 'Require feasibility audit' in client.get('/journal/export?format=md').text
        assert len(client.get('/journal/export?format=jsonl').text.splitlines())==len(after)
    # restart retains both original decision and human review
    with TestClient(main.app) as client: assert client.get('/journal').json()['events']==after
