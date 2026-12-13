"""v0.8.4 stage A: audit, preassign, verify and freeze Dataset v3.
No new neural sweep, selector fitting, or modification of v2.
"""
import argparse
import itertools
from collections import Counter
from pathlib import Path
from app import dataset_expansion as de, expanded_benchmark as eb, graph_feature_experiment as v80
from app import fleet_or, fleet_schema, objective_eval, algorithm_selector as sel, graph_encoder_v081 as graph

VERSION='0.8.4'
SEED=42
require=de.require
FIELDS=('case_id','region','raw_type','stops','vehicles','minimize_vehicles','raw_sha256','canonical_sha256','artifact_sha256','fleet_feasibility_status')

def validate_v2(path):
    require(Path(path).name=='frozen_dataset_v2.json' and de.sha(path)=='7e9ca93a2e4c146a448e558d1d1890e6fdbac4f7242af7c6ef6152279e896b8f','v2 file mismatch')
    m=de.read(path)
    require(m['dataset_version']==2 and m['status']=='FROZEN_EXPLORATORY' and m['manifest_sha256_self']==v80.PIN_V2==de.digest({k:v for k,v in m.items() if k!='manifest_sha256_self'}),'v2 digest mismatch')
    return m

def rejection(r):
    reasons=[]
    if r['fleet_schema_status']!='PRESERVED':reasons.append('SCHEMA_NOT_PRESERVED')
    if not r['or_adapter_supported']:reasons.append('OR_ADAPTER_REJECTED')
    if r.get('unmodeled_fields'):reasons.append('UNMODELED_FIELDS')
    if (r.get('fleet_features') or {}).get('precedence'):reasons.append('PRECEDENCE')
    # Multiple-window OR semantics exist, but the frozen neural ranker has not
    # been qualified for this extension. Defer rather than simplify constraints.
    if (r.get('fleet_features') or {}).get('multiple_windows'):reasons.append('MULTIPLE_WINDOWS_DEFERRED')
    if r.get('raw_type') not in ('cvrp','cvrptw','vrp','vrptw','tsp'):reasons.append('UNKNOWN_TYPE')
    if not r.get('stops',0) or not r.get('vehicles',0):reasons.append('EMPTY')
    if type(r.get('minimize_vehicles')) is not bool:reasons.append('OBJECTIVE_FLAG')
    if r.get('fleet_feasibility_status') not in ('PROVEN_INFEASIBLE','FEASIBILITY_UNKNOWN'):reasons.append('PROOF_SEMANTICS')
    return reasons

def structure_signature(p):
    # Exact index-aligned locations, visits and fleet ignoring source IDs.
    # Exclude travel matrix to screen natural perturbations even when coarse
    # travel summary buckets differ. No claim of permutation-invariant matching.
    def strip(rows):return [{k:v for k,v in r.items() if k!='id'} for r in rows]
    return de.digest([p['locations'],strip(p['visits']),strip(p['fleet']),p['source_objective'],p['source_extras']])

def rank(g,salt):return de.digest([VERSION,SEED,salt,g])

def linkage_inventory(report,v2,extra_links):
    """Report connected components, including paths through non-v2 cases."""
    by={r['case_id']:r for r in report['rows']}
    old={r['case_id']:r for r in v2['plan']['rows']}
    typed={}
    def add(groups,kind):
        for ids in groups:
            key=tuple(sorted(set(ids)))
            if len(key)>1:typed.setdefault(key,set()).add(kind)
    add(report['coarse_similarity_review_groups'],'coarse_similarity')
    add(v2['plan']['group_links'],'frozen_v2_link')
    add(extra_links,'index_aligned_structure')
    for k,groups in report['exact_duplicate_groups'].items():add(groups,'exact_'+k)
    mapping=eb.group_map(by,sorted(typed))
    components=eb.buckets(by,mapping)
    conflicts=[]
    for root,members in sorted(components.items()):
        frozen=[old[c] for c in members if c in old]
        roles=sorted({r['split'] for r in frozen})
        groups=sorted({r['group_id'] for r in frozen})
        if len(groups)<=1 and len(roles)<=1:continue
        folds=[]
        for fold in v2['plan']['cv_v2_train']:
            blocks={k:sorted(set(members)&set(fold[k])) for k in ('fit_ids','calibration_dependence_ids','test_ids')}
            if sum(bool(x) for x in blocks.values())>1:
                folds.append({'fold':fold['fold'],'partitions':blocks})
        conflicts.append({'component_id':root,'members':members,'old_groups':groups,'old_roles':roles,
                          'old_cases':[{'case_id':r['case_id'],'group_id':r['group_id'],'split':r['split']} for r in frozen],
                          'cross_role':len(roles)>1,'cross_fold_partitions':folds,
                          'edges':[{'case_ids':list(ids),'sources':sorted(kinds)} for ids,kinds in sorted(typed.items()) if mapping[ids[0]]==root]})
    return conflicts


def make_plan(report,v2,extra_links):
    by={r['case_id']:r for r in report['rows']}
    old={r['case_id']:r for r in v2['plan']['rows']}
    require(len(by)==len(report['rows']) and set(old)<=set(by),'inventory mismatch')
    for cid,r in old.items():
        require(all(by[cid][k]==r[k] for k in FIELDS),'v2 source drift: '+cid)
    links=list(report['coarse_similarity_review_groups'])+list(v2['plan']['group_links'])+list(extra_links)
    for gs in report['exact_duplicate_groups'].values():links.extend(gs)
    links=sorted({tuple(sorted(x)) for x in links if len(x)>1})
    mapping=eb.group_map(by,links)
    old_groups=eb.buckets(old,mapping)
    # Never silently alter an old fold or group partition. New evidence of
    # cross-role or cross-fold linkage must be reviewed before any training.
    for members in old_groups.values():
        require(len({old[c]['split'] for c in members})==1,'new linkage crosses frozen v2 roles: '+','.join(members)+'; run review-links')
        require(len({old[c]['group_id'] for c in members})==1,'new linkage merges frozen v2 groups; review required: '+','.join(members)+'; run review-links')
    candidates=[];excluded={}
    for cid,r in sorted(by.items()):
        if cid in old:continue
        reasons=rejection(r)
        if r['category']!='CONTRACT_EXTENSION_REVIEW':reasons.append('NOT_CONTRACT_EXTENSION')
        if mapping[cid] in old_groups and old[old_groups[mapping[cid]][0]]['split']!='train':
            reasons.append('LINKED_TO_FROZEN_DEVELOPMENT_OR_EU')
        if reasons:excluded[cid]=sorted(set(reasons))
        else:candidates.append(cid)
    require(candidates,'no eligible expansion candidates')
    groups=eb.buckets(candidates,mapping)
    free=[g for g in groups if g not in old_groups]
    # Reserve ~20% of independent new groups as a new-cohort evaluation set.
    # Already exposed source inventory is not an external blind test.
    ranked=sorted(free,key=lambda g:rank(g,'new-evaluation'))
    require(len(ranked)>=10,'too few independent new groups for expansion')
    held=set(ranked[:max(1,round(.2*len(ranked)))])
    rows=[]
    for cid,r in sorted(old.items()):
        rows.append(r|{'v3_group_id':mapping[cid],'v3_role':'v2_'+r['split']})
    for cid in candidates:
        rows.append({k:by[cid][k] for k in FIELDS}|{'v3_group_id':mapping[cid],
                     'v3_role':'new_evaluation' if mapping[cid] in held else 'new_train',
                     'origin':'contract_extension'})
    folds=[]
    new_train=[r for r in rows if r['v3_role']=='new_train']
    for fold in v2['plan']['cv_v2_train']:
        fit=set(fold['fit_ids']);test=set(fold['test_ids']);cal=set(fold['calibration_dependence_ids'])
        blocked={mapping[c] for c in test|cal}
        eligible=[r for r in new_train if r['v3_group_id'] not in blocked]
        # Linked-to-fit additions are allowed but counted separately from new
        # independent groups. Include whole new groups at each nested size.
        linked=[r['case_id'] for r in eligible if r['v3_group_id'] in old_groups]
        fresh=eb.buckets([r['case_id'] for r in eligible if r['v3_group_id'] not in old_groups],mapping)
        ordered=sorted(fresh,key=lambda g:rank(g,'fold:'+str(fold['fold'])))
        half=ordered[:len(ordered)//2]
        expand=lambda gs:sorted(fit|set(linked)|{c for g in gs for c in fresh[g]})
        sizes={'v2_only':sorted(fit),'half_new_groups':expand(half),'all_new_groups':expand(ordered)}
        for ids in sizes.values():
            require(not ({mapping[c] for c in ids}&blocked),'fold leakage')
        require(set(sizes['v2_only'])<=set(sizes['half_new_groups'])<=set(sizes['all_new_groups']),'not nested')
        folds.append(fold|{'nested_fit_ids':sizes,'linked_new_train_ids':sorted(linked),
                           'fresh_group_order':ordered,'blocked_new_train_ids':sorted(r['case_id'] for r in new_train if r['v3_group_id'] in blocked),
                           'fit_group_counts':{k:len({mapping[c] for c in ids}) for k,ids in sizes.items()}})
    return {'rows':rows,'candidate_ids':candidates,'excluded':excluded,'group_links':[list(x) for x in links],
            'groups':eb.buckets(set(old)|set(candidates),mapping),'counts':dict(Counter(r['v3_role'] for r in rows)),
            'new_group_counts':dict(Counter('evaluation' if g in held else 'linked_train' if g in old_groups else 'independent_train' for g in groups)),
            'folds':folds,'new_evaluation_ids':sorted(r['case_id'] for r in rows if r['v3_role']=='new_evaluation'),
            'limitations':['Existing source inventory is exposed, not new independent customers.',
                           'Exact index-aligned structure and coarse screening can miss reordered or geomasked duplicates.',
                           'Contract extension includes single-vehicle/no-capacity/type changes; data-size and regime-diversity effects are confounded.',
                           'New evaluation groups are reserved before solver outcomes; not external blind test.']}

def audit_inputs(profile,v1,v2_path):
    m=validate_v2(v2_path)
    report=de.audit(profile,v1)
    require(report['counts']=={'OLD_INCLUDED':84,'REGION_EXTENSION_REVIEW':38,'CONTRACT_EXTENSION_REVIEW':142},'source inventory drift')
    require(de.sha(v1)==m['source']['v1_file_sha256'] and Path(profile).name==m['source']['profile_id'],'v1/profile mismatch')
    sig={};by={r['case_id']:r for r in report['rows']}
    for r in report['rows']:
        if r['fleet_schema_status']=='PRESERVED':
            p=eb.load_case(profile,r)
            sig.setdefault(structure_signature(p),[]).append(r['case_id'])
    links=[sorted(ids) for ids in sig.values() if len(ids)>1]
    return m,report,links


def review_links(profile,v1,v2_path,output):
    m,report,links=audit_inputs(profile,v1,v2_path)
    conflicts=linkage_inventory(report,m,links)
    by={r['case_id']:r for r in report['rows']}
    pairs=sorted({tuple(pair) for c in conflicts for edge in c['edges'] for pair in itertools.combinations(edge['case_ids'],2)})
    review=[eb.compare_pair(eb.load_case(profile,by[a]),eb.load_case(profile,by[b])) for a,b in pairs if all(by[c]['fleet_schema_status']=='PRESERVED' for c in (a,b))]
    evidence={'version':VERSION,'status':'REVIEW_REQUIRED' if conflicts else 'NO_LINKAGE_CONFLICT',
              'source':{'v1_file_sha256':de.sha(v1),'v2_file_sha256':de.sha(v2_path),'v2_self_sha256':m['manifest_sha256_self'],
                        'audit_digest':de.digest(report),'profile_id':Path(profile).name,'implementation_sha256':de.sha(Path(__file__))},
              'conflicts':conflicts,'pair_review':review,
              'limitations':['No change to v2 roles or folds. No solver run or v3 freeze.', 'Positional structure screening is not proof of duplicate identity or independent customers.']}
    output.mkdir(parents=True,exist_ok=False)
    eb.write_new(output/'linkage_review.json',evidence)
    print('Linkage review:',len(conflicts),'conflicting components; SHA256:',de.sha(output/'linkage_review.json'),flush=True)
    for c in conflicts:print(c['component_id'],c['members'],'old groups:',c['old_groups'],'roles:',c['old_roles'],'cross-fold:',[x['fold'] for x in c['cross_fold_partitions']],flush=True)
    return evidence


def inspect(profile,v1,v2_path):
    m,report,links=audit_inputs(profile,v1,v2_path)
    by={r['case_id']:r for r in report['rows']}
    plan=make_plan(report,m,links)
    # Compare all screened pairs involving selected or original cases.
    included=set(plan['candidate_ids'])|{r['case_id'] for r in m['plan']['rows']}
    pairs=sorted({tuple(pair) for ids in plan['group_links'] for pair in itertools.combinations(sorted(ids),2)
                  if set(pair)&included and all(by[c]['fleet_schema_status']=='PRESERVED' for c in pair)})
    review=[eb.compare_pair(eb.load_case(profile,by[a]),eb.load_case(profile,by[b])) for a,b in pairs]
    source={'v2_file_sha256':de.sha(v2_path),'v2_self_sha256':m['manifest_sha256_self'],
            'v1_file_sha256':de.sha(v1),'profile_id':Path(profile).name,
            'source_audit_digest':de.digest(report),'source':report['source'],
            'implementation_sha256':de.sha(Path(__file__)),
            'module_sha256':{Path(x.__file__).name:de.sha(Path(x.__file__)) for x in (de,eb,fleet_schema,fleet_or,objective_eval,sel,graph)}}
    return plan,review,source

def prepare(profile,v1,v2,output):
    plan,review,source=inspect(profile,v1,v2)
    output.mkdir(parents=True,exist_ok=False)
    eb.write_new(output/'plan.json',plan);eb.write_new(output/'pair_review.json',review)
    by={r['case_id']:r for r in plan['rows']};records=[]
    for cid in plan['candidate_ids']:
        row=by[cid];dest=output/'cases'/cid;dest.mkdir(parents=True)
        try:
            p=eb.load_case(profile,row);ds,cs=fleet_or.supported(p)
            # Exercise exactly the frozen selector and operator input transforms.
            x=sel.features(p,ds,cs);g=graph.graph_input(p)
            sol=fleet_or.solve(p,eb.SECONDS,SEED);score=eb.verified_score(p,sol,row)
            eb.write_new(dest/'solution.json',sol);eb.write_new(dest/'score.json',score)
            r={'case_id':cid,'status':'VERIFIED','objective_vector':score['vector'],
               'algorithm_seconds':sol['meta']['algorithm_seconds'],'solution_sha256':de.sha(dest/'solution.json'),
               'score_sha256':de.sha(dest/'score.json'),'scalar_features':x,'graph_nodes':len(g['x'])}
        except Exception as e:r={'case_id':cid,'status':'BLOCKED','reason':str(e)}
        eb.write_new(dest/'result.json',r);records.append(r);print(cid,r['status'],flush=True)
    proposal={'version':VERSION,'status':'REVIEW_REQUIRED_NOT_FROZEN','source':source,
              'plan_sha256':de.sha(output/'plan.json'),'pair_review_sha256':de.sha(output/'pair_review.json'),
              'gate_pass':all(r['status']=='VERIFIED' for r in records),'evidence':records,
              'counts':plan['counts'],'new_group_counts':plan['new_group_counts'],
              'exclusion_reasons':dict(Counter(x for rs in plan['excluded'].values() for x in rs)),
              'protocol':{'seed':SEED,'nominal_seconds':eb.SECONDS,'algorithm':fleet_or.ALGORITHM}}
    eb.write_new(output/'proposal.json',proposal)
    print('Proposal SHA256:',de.sha(output/'proposal.json'),'gate_pass:',proposal['gate_pass'],'counts:',plan['counts'],'groups:',plan['new_group_counts'],flush=True)
    return proposal

def freeze(profile,v1,v2,evidence,expected,reviewer,rationale):
    require(reviewer.strip() and rationale.strip(),'human review required')
    dest=v2.parent/'frozen_dataset_v3.json';require(not dest.exists(),'v3 already exists')
    p=de.read(evidence/'proposal.json')
    require(de.sha(evidence/'proposal.json')==expected and p['gate_pass'] is True,'proposal changed or blocked')
    plan,pairs,source=inspect(profile,v1,v2)
    require(source==p['source'] and plan==de.read(evidence/'plan.json') and pairs==de.read(evidence/'pair_review.json'),'proposal source/plan drift')
    require(de.sha(evidence/'plan.json')==p['plan_sha256'] and de.sha(evidence/'pair_review.json')==p['pair_review_sha256'],'proposal evidence hash mismatch')
    records=p['evidence'];by={r['case_id']:r for r in plan['rows']}
    require(len(records)==len(plan['candidate_ids']) and {r['case_id'] for r in records}==set(plan['candidate_ids']),'verification inventory mismatch')
    for r in records:
        cid=r['case_id'];d=evidence/'cases'/cid
        require(r['status']=='VERIFIED' and de.read(d/'result.json')==r,'result mismatch')
        require(de.sha(d/'solution.json')==r['solution_sha256'] and de.sha(d/'score.json')==r['score_sha256'],'route evidence mismatch')
        case=eb.load_case(profile,by[cid]);sol=de.read(d/'solution.json');sc=eb.verified_score(case,sol,by[cid])
        require(sc==de.read(d/'score.json') and sc['vector']==r['objective_vector'] and sol['meta']['algorithm_seconds']==r['algorithm_seconds'],'route replay mismatch')
    validate_v2(v2)
    m={'version':VERSION,'dataset_version':3,'status':'FROZEN_EXPLORATORY','source':source,'proposal_sha256':expected,
       'review':{'reviewer':reviewer.strip(),'rationale':rationale.strip()},'plan':plan,'verification_evidence':records,
       'limitations':plan['limitations']+['OR and input-transform gate only; native neural sweep compatibility and retraining not yet established.']}
    m['manifest_sha256_self']=de.digest(m);eb.write_new(dest,m)
    print('Frozen:',dest,'SHA256:',m['manifest_sha256_self'],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('prepare','freeze','review-links'):
        s=sub.add_parser(command)
        for name in ('profile','v1','v2','evidence-dir'):s.add_argument('--'+name,type=Path,required=True)
        if command=='freeze':
            for name in ('expected-sha','reviewer','rationale'):s.add_argument('--'+name,required=True)
    a=p.parse_args()
    require(not any(a.evidence_dir.resolve().is_relative_to(x.resolve()) for x in (a.profile,a.v1.parent,a.v2.parent)),'evidence overlaps immutable source')
    if a.command=='review-links':
        review_links(a.profile,a.v1,a.v2,a.evidence_dir)
    elif a.command=='prepare':
        if not prepare(a.profile,a.v1,a.v2,a.evidence_dir)['gate_pass']:raise SystemExit(2)
    else:freeze(a.profile,a.v1,a.v2,a.evidence_dir,a.expected_sha,a.reviewer,a.rationale)

if __name__=='__main__':main()
