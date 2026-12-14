"""A.2b: review, OR qualification and explicitly approved replay-checked v4 freeze."""
import argparse
from collections import Counter
from pathlib import Path
from app import ortec_review_v085 as rev, ortec_adapter_v085 as ad
from app import dataset_expansion as de, expanded_benchmark as eb, fleet_verify
require=de.require

def inspect(a):
    r=rev.inspect(a.source,a.inventory,a.profile,a.v1,a.v3)
    r['source']['qualification_implementation_sha256']=de.sha(__file__)
    r['source']['fleet_verify_sha256']=de.sha(fleet_verify.__file__)
    return r

def load_review(a):
    require(de.sha(a.review)==a.expected_sha,'review hash mismatch')
    r=de.read(a.review)
    require(inspect(a)==r,'review/source drift')
    return r

def selected(r):
    rows=[x for x in r['plan']['external_rows'] if x['role'] in ('external_train','external_evaluation')]
    require(rows and len({x['case_id'] for x in rows})==len(rows),'selected inventory')
    return rows

def case_input(a,row,entries,review):
    src=rev.load_external(a.source,row,entries);p=ad.adapt(src,row['case_id'])
    require(de.digest(p)==review['plan']['transforms'][row['case_id']]['adapter_sha256'],'adapter drift')
    return src,p

def qualify(a):
    review=load_review(a);entries=rev.source_entries()
    a.output.mkdir(parents=True,exist_ok=False)
    evidence=[]
    for row in selected(review):
        cid=row['case_id'];dest=a.output/'cases'/cid;dest.mkdir(parents=True)
        try:
            src,p=case_input(a,row,entries,review);ds,cs=ad.quantities(src,p)
            sol=ad.fleet_or.construct(p,ad.SECONDS,ad.SEED,ds,cs)
            sc=ad.qualification(src,p,sol)
            eb.write_new(dest/'solution.json',sol);eb.write_new(dest/'score.json',sc)
            rec={'case_id':cid,'status':'VERIFIED' if sc['nonempty'] else 'EMPTY_REVIEW_REQUIRED',
                 'solution_sha256':de.sha(dest/'solution.json'),'score_sha256':de.sha(dest/'score.json'),**sc}
        except Exception as e:
            rec={'case_id':cid,'status':'BLOCKED','reason':str(e)}
        eb.write_new(dest/'result.json',rec);evidence.append(rec)
        print(cid,rec['status'],flush=True)
    prop={'version':'0.8.5','status':'REVIEW_REQUIRED_NOT_FROZEN','review_sha256':a.expected_sha,'task':ad.TASK,
          'gate_pass':bool(evidence) and all(r['status']=='VERIFIED' for r in evidence),'evidence':evidence,
          'counts':dict(Counter(r['status'] for r in evidence))}
    eb.write_new(a.output/'proposal.json',prop)
    print('Proposal SHA256:',de.sha(a.output/'proposal.json'),'gate_pass:',prop['gate_pass'],'counts:',prop['counts'],flush=True)

def freeze(a):
    require(a.reviewer.strip() and a.rationale.strip(),'explicit human review required')
    dest=a.v3.parent/'frozen_dataset_v4.json'
    require(not dest.exists(),'v4 already exists')
    review=load_review(a);path=a.evidence/'proposal.json'
    require(de.sha(path)==a.proposal_sha,'proposal hash mismatch')
    prop=de.read(path)
    require(prop['gate_pass'] is True and prop['review_sha256']==a.expected_sha and
            prop['task']==ad.TASK and prop['status']=='REVIEW_REQUIRED_NOT_FROZEN','proposal not qualified')
    rows={r['case_id']:r for r in selected(review)};records=prop['evidence']
    require(len(records)==len(rows) and {r['case_id'] for r in records}==set(rows),'qualification inventory mismatch')
    require(prop['counts']=={'VERIFIED':len(rows)},'qualification count mismatch')
    entries=rev.source_entries()
    for rec in records:
        cid=rec['case_id'];d=a.evidence/'cases'/cid
        require(rec['status']=='VERIFIED' and de.read(d/'result.json')==rec,'result drift')
        require(de.sha(d/'solution.json')==rec['solution_sha256'] and de.sha(d/'score.json')==rec['score_sha256'],'route evidence drift')
        src,p=case_input(a,rows[cid],entries,review)
        sc=ad.qualification(src,p,de.read(d/'solution.json'))
        require(sc==de.read(d/'score.json') and all(rec[k]==v for k,v in sc.items()) and sc['nonempty'],'independent replay mismatch')
    m={'version':'0.8.5','dataset_version':4,'status':'FROZEN_EXPLORATORY','task':ad.TASK,
       'base_v3_sha256':rev.PIN_V3,'source':review['source'],'review_sha256':a.expected_sha,'proposal_sha256':a.proposal_sha,
       'review':{'reviewer':a.reviewer.strip(),'rationale':a.rationale.strip()},'plan':review['plan'],
       'verification_evidence':records,
       'limitations':review['plan']['limitations']+['OR qualification only; native ranker and sweep pending.']}
    m['manifest_sha256_self']=de.digest(m);eb.write_new(dest,m)
    print('Frozen:',dest,'SHA256:',de.sha(dest),'self:',m['manifest_sha256_self'],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('review','qualify','freeze'):
        q=sub.add_parser(command)
        for key in ('source','inventory','profile','v1','v3'):q.add_argument('--'+key,type=Path,required=True)
        if command!='review':
            q.add_argument('--review',type=Path,required=True);q.add_argument('--expected-sha',required=True)
        if command!='freeze':q.add_argument('--output',type=Path,required=True)
        else:
            q.add_argument('--evidence',type=Path,required=True);q.add_argument('--proposal-sha',required=True)
            q.add_argument('--reviewer',required=True);q.add_argument('--rationale',required=True)
    a=p.parse_args()
    if a.command!='freeze':
        require(not a.output.exists() and not any(a.output.resolve().is_relative_to(x.resolve())
                for x in (a.source,a.profile)),'new output outside source inputs required')
    if a.command=='review':
        r=inspect(a);a.output.parent.mkdir(parents=True,exist_ok=True);eb.write_new(a.output,r)
        print('Review SHA256:',de.sha(a.output),'counts:',r['plan']['counts'],'groups:',r['plan']['group_counts'],flush=True)
        print('REVIEW_REQUIRED_NOT_FROZEN — no solver execution',flush=True)
    elif a.command=='qualify':qualify(a)
    else:freeze(a)

if __name__=='__main__':main()
