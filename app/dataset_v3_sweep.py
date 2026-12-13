"""Stage B: validate reviewed frozen v3 and replay new stored sweep evidence."""
from pathlib import Path
from collections import Counter
import math
from app import dataset_expansion as de, expanded_benchmark as eb, graph_feature_experiment as v80
from app import fleet_or, objective_eval, algorithm_selector as sel, portfolio as pf
from app import selector_calibration as cal

VERSION='0.8.4'
PIN_PROPOSAL='6c42c5d6054d1b146815a8cb56fcddbfc3503b012bd343cd5ad5ec8b8c495f50'
PIN_PLAN='0fb2f4a6c7433871701b9f733c545529af30d3f42c9a864298c4e774cac3bf78'
PIN_RECORDS='b99cef61daae1ec45856d48bb14dad1e1450c89c326943781c4d48ae826f3356'
PIN_SOURCE='d7e4dcc4cb8cc79d63564cc884e4eea208e4e34fa7b99fc5ab244f31b8879058'
require=de.require

def frozen(root,profile,v2):
    path=Path(root)/'fleet_selections/frozen_dataset_v3.json'
    m=de.read(path)
    require(m['version']==VERSION and m['dataset_version']==3 and m['status']=='FROZEN_EXPLORATORY','frozen v3 required')
    require(m['manifest_sha256_self']==de.digest({k:v for k,v in m.items() if k!='manifest_sha256_self'}),'v3 self digest mismatch')
    require(m['proposal_sha256']==PIN_PROPOSAL and de.digest(m['plan'])==PIN_PLAN and de.digest(m['verification_evidence'])==PIN_RECORDS and de.digest(m['source'])==PIN_SOURCE,'v3 differs from reviewed proposal')
    require(all(m['review'][k].strip() for k in ('reviewer','rationale')),'missing review')
    require(m['source']['v2_self_sha256']==v2['manifest_sha256_self'] and m['source']['profile_id']==Path(profile).name,'v3 source mismatch')
    plan=m['plan'];rows=plan['rows'];by={r['case_id']:r for r in rows}
    require(len(rows)==len(by)==258 and Counter(r['v3_role'] for r in rows)=={'v2_train':74,'v2_development':21,'v2_eu_exploratory':27,'new_train':109,'new_evaluation':27},'v3 inventory mismatch')
    new=[r for r in rows if r['v3_role'] in ('new_train','new_evaluation')]
    require(len(new)==136 and {r['case_id'] for r in new}==set(plan['candidate_ids']),'new inventory mismatch')
    require(len({r['v3_group_id'] for r in new})==136 and not ({r['v3_group_id'] for r in new}&{r['v3_group_id'] for r in rows if r['v3_role'].startswith('v2_')}),'unexpected new group links')
    return m,path,new

def provenance(training_dir,v2,source,v3,path):
    return v80.measurement_source(training_dir,v2,source)|{
        'stage_version':VERSION,'v3_file_sha256':de.sha(path),'v3_self_sha256':v3['manifest_sha256_self'],
        'v3_proposal_sha256':PIN_PROPOSAL,'v3_plan_digest':PIN_PLAN,
        'protocol':'frozen v074 rankers, four independent restart budgets per arm, all 136 new cases'}

def validate_case(directory,row,r,profile,historical):
    """Validate stored measurements and independently replay all 16 routes."""
    cid=row['case_id'];directory=Path(directory)
    require(r['case_id']==cid and r['status']=='VERIFIED' and r['v3_role']==row['v3_role'] and r['group_id']==row['v3_group_id'],'case role/status mismatch')
    require(all(r[k]==row[k] for k in ('artifact_sha256','stops','vehicles')),'case identity mismatch')
    require(r['split']==row['v3_role'],'new split mismatch')
    p=eb.load_case(profile,row);ds,cs=fleet_or.supported(p)
    x=sel.features(p,ds,cs)
    require(set(r['features'])==set(sel.FEATURES) and all(math.isclose(x[k],r['features'][k],rel_tol=1e-12,abs_tol=1e-12) for k in sel.FEATURES),'scalar feature drift')
    require(set(r['measurements'])=={str(u) for u in sel.LEVELS},'missing levels')
    for u in sel.LEVELS:
        require(set(r['measurements'][str(u)])==set(pf.ARMS),'missing arms')
        for a in pf.ARMS:
            case=directory/f'budget_{u}';sol=de.read(case/(a+'_solution.json'));score=objective_eval.score(p,sol)
            met=r['measurements'][str(u)][a];meta=sol['meta']
            require(sol['instance']==cid and score==de.read(case/(a+'_verification.json')) and score['vector']==met['objective_vector'],'solution replay mismatch')
            require(all(met[k]==score['verification'][k] for k in ('served_count','unserved_count','used_vehicle_count','total_travel_seconds','all_served')),'measurement mismatch')
            require(meta['arm']==a and meta['seed']==v80.SEED and meta['topk']==historical['topk'] and meta['budget_mode']=='evaluations' and meta['budget_limit']==v80.CAP*u//4,'protocol mismatch')
            require(all(meta[k]==met[k] for k in ('evaluations','algorithm_seconds','stop_reason')),'budget metadata drift')
            require(type(met['evaluations']) is int and 0<=met['evaluations']<=v80.CAP*u//4 and met['stop_reason']!='safety_timeout' and math.isfinite(met['algorithm_seconds']) and met['algorithm_seconds']>=0,'invalid search budget')
            require(not(score['verification']['all_served'] and row['fleet_feasibility_status']=='PROVEN_INFEASIBLE'),'proof contradiction')
    return r

def load_new(directory,root,training_dir,profile):
    """Stage C input gate; new evaluation rows are never labeled as train."""
    old,cap,source,v2,meta=v80.inputs(root,training_dir,profile)
    v3,path,rows=frozen(root,profile,v2)
    d=Path(directory);cfg=de.read(d/'config.json');summary=de.read(d/'summary.json')
    expected=provenance(training_dir,v2,source,v3,path)
    require(all(cfg.get(k)==v for k,v in expected.items()),'v3 sweep provenance mismatch')
    historical=de.read(Path(training_dir)/'config.json')
    require(cfg['native_source_hashes']==historical['source_hashes'],'native source mismatch')
    for k in ('backend','checkpoint_format','mlx_version','jax_version','flax_version','optax_version'):
        if k in historical:require(cfg['backend'].get(k)==historical[k],'backend mismatch')
    require(summary['gate_pass'] is True and summary['cases']==summary['verified_cases']==136 and de.sha(d/'measurements.json')==summary['measurements_sha256'] and de.sha(d/'config.json')==summary['config_sha256'],'incomplete sweep')
    rs=de.read(d/'measurements.json');by={r['case_id']:r for r in rs}
    require(len(rs)==len(by)==136 and set(by)=={r['case_id'] for r in rows},'sweep inventory mismatch')
    for row in rows:
        cid=row['case_id'];case=d/'cases'/cid
        require(by[cid]==de.read(case/'result.json'),'case evidence mismatch')
        validate_case(case,row,by[cid],profile,historical)
    return rs,v3
