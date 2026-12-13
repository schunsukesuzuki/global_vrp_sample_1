import hashlib
import json
from pathlib import Path

import pytest

from app import selector_diagnostics as sd


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(d):
    cap = 100
    arms = sd.ARMS
    names = ['unserved_count', 'total_travel_seconds']
    uniform = dict.fromkeys(arms,25)
    decision = {'protocol':'bayesian-portfolio-v1','uniform_caps':uniform,'selected_caps':uniform,'proposed_caps':uniform,'reason':'insufficient_posterior_advantage','ood_distance':0.2,'ood_threshold':1,'proposed_p_win':0.,'proposed_p_loss':0.,'posterior_predictions':{f'{a}:{u}':{'objective_quantiles_05_50_95':[[0,0],[1,10],[2,20]],'runtime_seconds_quantiles_05_50_95':[0,1,2]} for a in arms for u in range(1,5)}}
    allocations = {'uniform':uniform,'adaptive':uniform,'nn_only':{a:50 if a in arms[2:] else 0 for a in arms}}
    allocations.update({a:{b:cap if a==b else 0 for b in arms} for a in arms})
    row = {'case_id':'val','split':'na_validation','status':'VERIFIED','features':{'minimize_vehicles':0.},'decision':decision,'policies':{}}
    case = d/'cases'/'val'
    write(case/'decision_before_search.json',decision)
    for policy,caps in allocations.items():
        alternatives = []
        for arm,budget in caps.items():
            if not budget:
                continue
            v = [0,10] if arm==arms[0] and budget==100 else [1,10]
            meta = {'objective_vector':v,'budget_mode':'evaluations','budget_limit':budget,'evaluations':budget,'algorithm_seconds':1.,'stop_reason':'evaluation_cap','incumbent_trace':[{'objective_vector':[3,0],'evaluations':0,'elapsed_seconds':0.},{'objective_vector':v,'evaluations':budget,'elapsed_seconds':1.}]}
            sol = {'meta':meta}
            ver = {'priority':names,'vector':v,'verification':{'feasible':True,**dict(zip(names,v))}}
            write(case/policy/(arm+'_solution.json'),sol)
            write(case/policy/(arm+'_verification.json'),ver)
            alternatives.append({'arm':arm,'objective_vector':v,'evaluations':budget,'algorithm_seconds':1.,'stop_reason':'evaluation_cap'})
        winner = min(alternatives,key=lambda a:(a['objective_vector'],arms.index(a['arm'])))
        for suffix in ('solution','verification'):
            write(case/policy/f'recommended_{suffix}.json',sd.read(case/policy/(winner['arm']+'_'+suffix+'.json')))
        rec = {'status':'VERIFIED','objective_priority':names,'objective_vector':winner['objective_vector'],'selected_arm':winner['arm'],'ranked_alternatives':alternatives,'allocated_evaluations':caps,'total_cap':cap,'evaluations':cap,'algorithm_seconds':float(len(alternatives)),'policy_wall_seconds':float(len(alternatives))+0.1}
        row['policies'][policy] = rec
        write(case/policy/'recommendation.json',rec)
    write(case/'result.json',row)
    (d/'case_results.jsonl').write_text(json.dumps(row)+'\n')
    frozen = {'rows':[{'case_id':'val','split':'na_validation','disposition':'INCLUDED'},{'case_id':'train','split':'na_train','disposition':'INCLUDED'}]}
    digest = hashlib.sha256(json.dumps(frozen,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    write(d/'frozen_dataset.json',dict(frozen,manifest_sha256_self=digest))
    cfg = {'version':'0.7.4','scope':'selector_validation','budget_mode':'evaluations','holdout_accessed':False,'limit':cap,'planned_ids':['val'],'manifest_sha256':digest,'model_run_id':'m','seed':42,'topk':4,'backend':'cpu','checkpoint_format':'test','source_hashes':{}}
    model = {'protocol':'bayesian-portfolio-v1','cap':cap,'train_ids':['train']}
    write(d/'source_selector_model.json',model)
    write(d/'source_selector_manifest.json',{**cfg,'protocol':model['protocol'],'train_ids':model['train_ids'],'hashes':{'selector_model.json':sd.sha(d/'source_selector_model.json')}})
    summary = {'gate_pass':True,'verified_cases':1}
    write(d/'config.json',cfg)
    write(d/'summary.json',summary)
    write(d/'status.json',{'phase':'complete','done':True,'config':cfg,'summary':summary,'results':[row],'processed':1,'total':1,'run_id':'test'})
    return case,row


def test_complete_diagnostics(tmp_path):
    fixture(tmp_path)
    report = sd.analyze(tmp_path)
    assert report['adaptive_vs_uniform'] == {'TIED':1}
    assert report['regret_outcomes'] == {'REGRESSED':1}
    assert report['cases'][0]['regret_vs_best_of_seven']['delta'] == 1
    assert report['allocation_totals'] == dict.fromkeys(sd.ARMS,25)
    assert report['marginal_90pct_coverage']['unserved_count']['count'] == 10
    assert report['budget_utilization']['adaptive'] == 1.
    assert all(x['hit'] is not None for x in report['cases'][0]['arm_time_to_uniform_final'])


def test_reject_tampered_decision(tmp_path):
    case,row = fixture(tmp_path)
    row['decision']['reason'] = 'changed'
    write(case/'decision_before_search.json',row['decision'])
    with pytest.raises(ValueError,match='saved decision mismatch'):
        sd.analyze(tmp_path)


def test_reject_model_tampering(tmp_path):
    fixture(tmp_path)
    with (tmp_path/'source_selector_model.json').open('a') as f:
        f.write(' ')
    with pytest.raises(ValueError,match='model hash mismatch'):
        sd.analyze(tmp_path)


def test_reject_incomplete(tmp_path):
    fixture(tmp_path)
    status = sd.read(tmp_path/'status.json')
    status['phase']='blocked'
    write(tmp_path/'status.json',status)
    with pytest.raises(ValueError,match='completed verified'):
        sd.analyze(tmp_path)


def test_trace_and_lexicographic_regret():
    assert sd.difference((0,1000),(1,1),['unserved','travel']) == {'outcome':'REGRESSED','metric':'unserved','delta':1}
    trace = [{'objective_vector':[2,1],'evaluations':0,'elapsed_seconds':0.}]
    assert sd.first_hit(trace,(1,100),(2,1),10,1.)['censored']
    trace.append({'objective_vector':[3,1],'evaluations':1,'elapsed_seconds':0.1})
    with pytest.raises(ValueError,match='nonmonotone'):
        sd.first_hit(trace,(1,100),(3,1),10,1.)


def test_reject_replay_budget_tampering(tmp_path):
    case,_ = fixture(tmp_path)
    path = case/'uniform'/'unrestricted_solution.json'
    sol = sd.read(path)
    sol['meta']['budget_limit'] = 26
    write(path,sol)
    with pytest.raises(ValueError,match='arm evidence mismatch'):
        sd.analyze(tmp_path)
