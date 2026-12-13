"""v0.7.9.1: expanded cohort proposal, route verification, and group-aware split plans."""
import argparse
import gzip
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from app import dataset_expansion as de, fleet_schema, fleet_or, objective_eval

VERSION = '0.7.9.1'
SEED = 42
SECONDS = 5.0
TARGET_NEW_DEV = 10
FOLDS = 5
require = de.require


def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def load_case(profile, row):
    cid = row['case_id']
    require(re.fullmatch(r'pb-\d+', cid), 'invalid case id')
    path = Path(profile)/'fleet_cases'/f'{cid}.json.gz'
    require(de.sha(path)==row['artifact_sha256'], 'artifact changed: '+cid)
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        p = json.load(f)
    require(p['case_id']==cid and p['schema_version']==fleet_schema.VERSION, 'case identity mismatch')
    require(p['provenance']['raw_sha256']==row['raw_sha256'], 'raw source mismatch')
    require(fleet_schema.digest(fleet_schema.restore(p))==row['canonical_sha256'], 'canonical source mismatch')
    return p


def checked_audit(profile, frozen, report_path):
    # Rerun read-only integrity gate; reject stale or edited v0.7.9 reports.
    actual = de.audit(profile, frozen)
    require(actual==de.read(report_path), 'v0.7.9 report does not match current input audit')
    require(actual['counts']=={'OLD_INCLUDED':84,'REGION_EXTENSION_REVIEW':38,'CONTRACT_EXTENSION_REVIEW':142},
            'unexpected cohort; new protocol required')
    return actual


def compare_pair(p, q):
    """Index-aligned structural comparison; no claim of graph isomorphism."""
    fields = {}
    def no_ids(rows):
        return [{k:v for k,v in r.items() if k!='id'} for r in rows]
    for k in ('locations','visits','fleet','source_objective','source_extras'):
        a,b=p[k],q[k]
        fields[k+'_exact']=a==b
        if k in ('visits','fleet'):
            fields[k+'_ignoring_ids_exact']=no_ids(a)==no_ids(b)
    a,b=p['travel_seconds'],q['travel_seconds']
    matrix={'shape_a':[len(a),len(a[0])],'shape_b':[len(b),len(b[0])]}
    if matrix['shape_a']==matrix['shape_b']:
        n=0; equal=0; absdiff=0; magnitude=0; maxdiff=0
        for ar,br in zip(a,b):
            for x,y in zip(ar,br):
                d=abs(x-y); n+=1; equal+=x==y; absdiff+=d; magnitude+=x+y; maxdiff=max(maxdiff,d)
        matrix.update(entries=n, exact_fraction=equal/n, mean_abs_difference_seconds=absdiff/n,
                      normalized_l1=2*absdiff/magnitude if magnitude else 0.,
                      max_abs_difference_seconds=maxdiff)
    return {'pair':[p['case_id'],q['case_id']], 'fields':fields,'matrix':matrix,
            'decision':'KEEP_SAME_GROUP_CONSERVATIVE',
            'limitation':'Positional comparison; reordered nodes, geomasking and shared customer identity unresolved.'}


def group_map(ids, links):
    parent={cid:cid for cid in ids}
    def root(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    for link in links:
        members=[cid for cid in link if cid in parent]
        if members:
            for cid in members[1:]:
                a,b=root(members[0]),root(cid);parent[max(a,b)]=min(a,b)
    return {cid:root(cid) for cid in sorted(parent)}


def buckets(ids, mapping):
    out=defaultdict(list)
    for cid in sorted(ids):out[mapping[cid]].append(cid)
    return dict(out)


def rank(group, salt):
    return de.digest([VERSION, SEED, salt, group])


def subset_groups(groups, target, salt):
    """Deterministic whole-group subset, nearest feasible size; no labels/outcomes."""
    dp={0:()}
    for g in sorted(groups,key=lambda x:rank(x,salt)):
        for count,subset in list(dp.items()):
            n=count+len(groups[g])
            if n not in dp:dp[n]=subset+(g,)
    n=min(dp,key=lambda n:(abs(n-target),n>target,n))
    return set(dp[n])


def cv_plan(ids, mapping, salt):
    groups=buckets(ids,mapping)
    require(len(groups)>=FOLDS,'too few independent groups for outer folds')
    outer=[[] for _ in range(FOLDS)];sizes=[0]*FOLDS
    for g in sorted(groups,key=lambda g:(-len(groups[g]),rank(g,salt))):
        i=min(range(FOLDS),key=lambda j:(sizes[j],j))
        outer[i].append(g);sizes[i]+=len(groups[g])
    folds=[]
    for i,test_groups in enumerate(outer):
        pool={g:rs for g,rs in groups.items() if g not in test_groups}
        require(len(pool)>=2,'too few fit/calibration groups')
        # Around a quarter of the outer training cases, with no group split.
        target=max(1,round(.25*sum(map(len,pool.values()))))
        dep=subset_groups(pool,target,f'{salt}:inner:{i}')
        require(dep and dep!=set(pool),'empty fit or calibration partition')
        unpack=lambda gs:sorted(cid for g in gs for cid in groups[g])
        folds.append({'fold':i,'fit_ids':unpack(set(pool)-dep),'calibration_dependence_ids':unpack(dep),
                      'test_ids':unpack(test_groups)})
    return folds


def make_plan(report):
    rows={r['case_id']:r for r in report['rows']}
    old={cid:r['old_split'] for cid,r in rows.items() if r['category']=='OLD_INCLUDED'}
    new=set(report['region_extension_candidates'])
    require(len(new)==len(report['region_extension_candidates']) and not new&set(old),'candidate identity conflict')
    require(all(rows[cid]['category']=='REGION_EXTENSION_REVIEW' and rows[cid]['reasons']==['REGION_OUTSIDE_OLD_SCOPE'] for cid in new),'not region-only candidates')
    ids=set(old)|new
    links=list(report['coarse_similarity_review_groups'])
    for groups in report['exact_duplicate_groups'].values():links.extend(groups)
    # Union over the full inventory, then restrict: preserve transitive links through excluded cases.
    mapping=group_map(rows,links)
    members=buckets(ids,mapping)
    roles={'na_train':'train','na_validation':'development','eu_holdout':'eu_exploratory'}
    assigned={cid:roles[s] for cid,s in old.items()}
    fixed={};free={}
    for g,rs in members.items():
        used={assigned[cid] for cid in rs if cid in assigned}
        require(len(used)<=1,'group spans immutable old partitions: '+g)
        if used:
            role=next(iter(used))
            require(role!='eu_exploratory' or not set(rs)&new,'new case linked to old EU holdout: '+g)
            for cid in rs:assigned[cid]=role
            fixed[g]=role
        else:free[g]=rs
    already=sum(assigned.get(cid)=='development' for cid in new)
    dev=subset_groups(free,max(0,TARGET_NEW_DEV-already),'new-development')
    for g,rs in free.items():
        for cid in rs:assigned[cid]='development' if g in dev else 'train'
    require(set(assigned)==ids,'incomplete assignment')
    splits={s:sorted(cid for cid,role in assigned.items() if role==s) for s in roles.values()}
    require(all(splits.values()),'empty split')
    plan_rows=[{k:rows[cid][k] for k in ('case_id','region','raw_type','stops','vehicles','minimize_vehicles','raw_sha256','canonical_sha256','artifact_sha256','fleet_feasibility_status')}|
               {'split':assigned[cid],'group_id':mapping[cid],'old_split':old.get(cid),
                'origin':'dataset_v1' if cid in old else 'region_extension'} for cid in sorted(ids)]
    return {'rows':plan_rows,'splits':splits,'counts':dict(Counter(assigned.values())),
            'new_counts':dict(Counter(assigned[cid] for cid in new)),
            'groups':members,'group_links':links,
            'cv_v1_train':cv_plan([cid for cid in old if old[cid]=='na_train'],mapping,'v1'),
            'cv_v2_train':cv_plan(splits['train'],mapping,'v2'),
            'allocation_rule':'Whole-group deterministic subset closest to 10 new development cases; old roles fixed; no performance stratification or outcome-based selection.'}


def verified_score(p, solution, row):
    require(solution.get('instance')==row['case_id'],'solution identity mismatch')
    meta=solution['meta']
    require(solution.get('solver')==fleet_or.ALGORITHM and meta['seed']==SEED and meta['budget_seconds']==SECONDS,
            'OR protocol mismatch')
    elapsed=meta['algorithm_seconds']
    require(type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>=0,'invalid solver time')
    score=objective_eval.score(p,solution)
    require(not(score['verification']['all_served'] and row['fleet_feasibility_status']=='PROVEN_INFEASIBLE'),'proof contradiction')
    return score


def review_pairs(profile, report):
    rows={r['case_id']:r for r in report['rows']}
    links=list(report['coarse_similarity_review_groups'])
    for groups in report['exact_duplicate_groups'].values():links.extend(groups)
    pairs=sorted({tuple(sorted(pair)) for group in links for pair in itertools.combinations(group,2)})
    return [compare_pair(load_case(profile,rows[a]),load_case(profile,rows[b])) for a,b in pairs]


def source_record(profile, frozen, report_path):
    return {'profile_id':Path(profile).name,'v079_report_sha256':de.sha(report_path),
            'v1_file_sha256':de.sha(frozen),'v1_self_sha256':de.read(frozen)['manifest_sha256_self'],
            'implementation_sha256':de.sha(Path(__file__)),
            'module_sha256':{Path(m.__file__).name:de.sha(Path(m.__file__)) for m in (de,fleet_schema,fleet_or,objective_eval)},
            'verifier_sha256':de.sha(Path(objective_eval.__file__).with_name('fleet_verify.py'))}


def prepare(profile, frozen, report_path, output):
    report=checked_audit(profile,frozen,report_path)
    plan=make_plan(report)  # assignment before any solver invocation
    pairs=review_pairs(profile,report)
    source=source_record(profile,frozen,report_path)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write_new(output/'plan.json',plan);write_new(output/'pair_review.json',pairs)
    evidence=[]; rows={r['case_id']:r for r in report['rows']}
    for cid in sorted(report['region_extension_candidates']):
        dest=output/'cases'/cid;dest.mkdir(parents=True)
        row=rows[cid]
        try:
            p=load_case(profile,row)
            solution=fleet_or.solve(p,SECONDS,SEED)
            score=verified_score(p,solution,row)
            write_new(dest/'solution.json',solution);write_new(dest/'score.json',score)
            record={'case_id':cid,'status':'VERIFIED','objective_vector':score['vector'],
                    'algorithm_seconds':solution['meta']['algorithm_seconds'],
                    'within_nominal_seconds':solution['meta']['algorithm_seconds']<=SECONDS,
                    'solution_sha256':de.sha(dest/'solution.json'),'score_sha256':de.sha(dest/'score.json')}
        except Exception as e:
            record={'case_id':cid,'status':'BLOCKED','reason':str(e)}
        write_new(dest/'result.json',record);evidence.append(record)
        print(cid,record['status'],flush=True)
    proposal={'version':VERSION,'source':source,'status':'REVIEW_REQUIRED_NOT_FROZEN',
              'gate_pass':len(evidence)==38 and all(r['status']=='VERIFIED' for r in evidence),
              'protocol':{'algorithm':fleet_or.ALGORITHM,'nominal_seconds':SECONDS,'seed':SEED},
              'plan_sha256':de.sha(output/'plan.json'),'pair_review_sha256':de.sha(output/'pair_review.json'),
              'evidence':evidence,'counts':plan['counts'],
              'limitations':['OR constructive compatibility only; no neural compatibility or selector evaluation.',
                             'OR baseline optimizes coverage then travel; Objective B is independently scored, not necessarily optimized.',
                             'Soft time limit; overruns recorded, not exclusions. Empty verified routes retained.',
                             'All source cases previously exposed; group screening is conservative, not proof of independence.']}
    write_new(output/'proposal.json',proposal)
    print('Proposal:',output/'proposal.json','SHA256:',de.sha(output/'proposal.json'),
          'gate_pass:',proposal['gate_pass'],'counts:',plan['counts'],flush=True)
    return proposal


def freeze(profile, frozen, report_path, evidence_dir, expected_sha, reviewer, rationale):
    require(reviewer.strip() and rationale.strip(),'human reviewer and rationale required')
    dest=Path(frozen).parent/'frozen_dataset_v2.json'
    require(not dest.exists() and dest.resolve()!=Path(frozen).resolve(),'new Dataset v2 path required')
    e=Path(evidence_dir); proposal=de.read(e/'proposal.json')
    require(de.sha(e/'proposal.json')==expected_sha and proposal['gate_pass'] is True,'proposal changed or blocked')
    report=checked_audit(profile,frozen,report_path)
    source=source_record(profile,frozen,report_path)
    require(source==proposal['source'],'proposal source changed')
    plan=make_plan(report);pairs=review_pairs(profile,report)
    require(de.sha(e/'plan.json')==proposal['plan_sha256'] and de.read(e/'plan.json')==plan,'plan changed')
    require(de.sha(e/'pair_review.json')==proposal['pair_review_sha256'] and de.read(e/'pair_review.json')==pairs,'pair review changed')
    rows={r['case_id']:r for r in report['rows']};records=proposal['evidence']
    require(len(records)==38 and {r['case_id'] for r in records}==set(report['region_extension_candidates']),'evidence coverage mismatch')
    for r in records:
        cid=r['case_id'];d=e/'cases'/cid
        require(r['status']=='VERIFIED' and de.read(d/'result.json')==r,'result changed: '+cid)
        require(de.sha(d/'solution.json')==r['solution_sha256'] and de.sha(d/'score.json')==r['score_sha256'],'evidence changed: '+cid)
        sol=de.read(d/'solution.json')
        score=verified_score(load_case(profile,rows[cid]),sol,rows[cid])
        require(score==de.read(d/'score.json') and score['vector']==r['objective_vector'] and sol['meta']['algorithm_seconds']==r['algorithm_seconds'],'replay mismatch: '+cid)
    require(de.sha(frozen)==source['v1_file_sha256'],'v1 changed during freeze')
    manifest={'version':VERSION,'dataset_version':2,'status':'FROZEN_EXPLORATORY',
              'source':source,'proposal_sha256':expected_sha,'review':{'reviewer':reviewer.strip(),'rationale':rationale.strip()},
              'plan':plan,'verification_evidence':records,'limitations':proposal['limitations']}
    manifest['manifest_sha256_self']=de.digest(manifest)
    write_new(dest,manifest)
    print('Frozen:',dest,'SHA256:',manifest['manifest_sha256_self'])
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for command in ('prepare','freeze'):
        s=sub.add_parser(command)
        s.add_argument('--profile',type=Path,required=True);s.add_argument('--frozen',type=Path,required=True)
        s.add_argument('--audit',type=Path,required=True);s.add_argument('--evidence-dir',type=Path,required=True)
        if command=='freeze':
            s.add_argument('--expected-sha',required=True);s.add_argument('--reviewer',required=True);s.add_argument('--rationale',required=True)
    a=p.parse_args()
    require(a.frozen.name=='frozen_dataset.json','original Dataset v1 manifest required')
    require(not a.evidence_dir.resolve().is_relative_to(a.profile.resolve()) and not a.evidence_dir.resolve().is_relative_to(a.frozen.parent.resolve()),'evidence directory must be outside source profile and frozen manifest directory')
    if a.command=='prepare':
        result=prepare(a.profile,a.frozen,a.audit,a.evidence_dir)
        if not result['gate_pass']:raise SystemExit(2)
    else:freeze(a.profile,a.frozen,a.audit,a.evidence_dir,a.expected_sha,a.reviewer,a.rationale)


if __name__=='__main__':main()
