"""v0.7.6: case-block split conformal calibration of unserved-count intervals.
Train-only nested evaluation; no solver calls or allocation-rule changes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from app import algorithm_selector as sel, portfolio as pf

VERSION = '0.7.6'
ALPHA = 0.10
FOLDS = 5
CAL_SIZE = 10
FINAL_CAL_SIZE = 12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def load_training(directory):
    d = Path(directory)
    cfg, status, summary, manifest = (read(d/f) for f in ('config.json','status.json','summary.json','selector_manifest.json'))
    require(cfg['version']=='0.7.4' and cfg['scope']=='selector_train' and cfg['protocol']==sel.PROTOCOL and cfg['budget_mode']=='evaluations' and cfg['holdout_accessed'] is False, 'verified v0.7.4 Selector Train required')
    require(status['phase']=='complete' and status['done'] is True and summary['gate_pass'] is True and status['summary']==summary and status['config']==cfg, 'training incomplete')
    cap = cfg['limit']; sel.allocations(cap)
    keys = ('manifest_sha256','model_run_id','limit','seed','topk','backend','checkpoint_format','source_hashes')
    require(all(manifest[k]==cfg[k] for k in keys) and manifest['protocol']==sel.PROTOCOL, 'training provenance mismatch')
    require(set(manifest['hashes'])=={'selector_model.json','training_measurements.jsonl','selector_grouped_diagnostics.json'}, 'training hash inventory mismatch')
    for name,h in manifest['hashes'].items():
        require(sha(d/name)==h, 'training artifact hash mismatch: '+name)
    for name,h in cfg['source_hashes'].items():
        require(Path(name).name==name and sha(d/('frozen_'+name))==h, 'frozen source mismatch: '+name)
    for module in (sel,pf):
        p=Path(module.__file__); require(sha(p)==cfg['source_hashes'][p.name], 'local source mismatch: '+p.name)
    frozen=read(d/'frozen_dataset.json'); digest=frozen.pop('manifest_sha256_self')
    require(canonical(frozen)==digest==cfg['manifest_sha256'], 'frozen dataset mismatch')
    eligible={r['case_id']:r for r in frozen['rows'] if r['split']=='na_train' and r['disposition']=='INCLUDED'}
    rows=[json.loads(l) for l in (d/'training_measurements.jsonl').read_text().splitlines() if l.strip()]
    ids=[r['case_id'] for r in rows]
    model=read(d/'selector_model.json')
    require(ids==cfg['planned_ids']==manifest['train_ids']==model['train_ids'] and len(ids)==len(set(ids)) and set(ids)==set(eligible), 'train cohort mismatch')
    require(model['cap']==cap and model['protocol']==sel.PROTOCOL, 'source model mismatch')
    require(rows==status['results'] and status['processed']==status['total']==len(rows)==summary['verified_cases'], 'training inventory mismatch')
    for r in rows:
        cid=r['case_id']; source=eligible[cid]
        require(Path(cid).name==cid and cid not in ('.','..') and read(d/'cases'/cid/'result.json')==r, 'case evidence mismatch')
        require(r['stops']==source['stops'] and r['vehicles']==source['vehicles'] and r['artifact_sha256']==source['artifact_sha256'], 'case provenance mismatch')
    return rows, cap, {'run_id':status['run_id'],'manifest_sha256':digest,'training_measurements_sha256':sha(d/'training_measurements.jsonl'),'original_model_sha256':sha(d/'selector_model.json'),'config_sha256':sha(d/'config.json'),'selector_sha256':sha(Path(sel.__file__)),'seed':cfg['seed'],'model_run_id':cfg['model_run_id'],'backend':cfg['backend'],'topk':cfg['topk']}


def validate_rows(rows, cap):
    sel.allocations(cap)
    require(len(rows)>=20 and len({r['case_id'] for r in rows})==len(rows), 'need at least 20 unique train cases')
    for r in rows:
        require(r['split']=='na_train' and r['status']=='VERIFIED', 'NA Train verified only')
        n,k=r['stops'],r['vehicles']
        require(type(n) is int and n>0 and type(k) is int and k>0, 'invalid case size')
        require(set(r['features'])==set(sel.FEATURES) and all(math.isfinite(v) for v in r['features'].values()) and r['features']['minimize_vehicles'] in (0,1), 'invalid features')
        require(set(r['measurements'])=={str(u) for u in sel.LEVELS}, 'incomplete sweep levels')
        for u in sel.LEVELS:
            level=r['measurements'][str(u)]
            require(set(level)==set(pf.ARMS), 'incomplete sweep arms')
            for m in level.values():
                v=[m['unserved_count'],m['used_vehicle_count'],m['total_travel_seconds']]
                require(all(type(x) is int and x>=0 for x in v) and v[0]<=n and v[1]<=min(k,n-v[0]), 'invalid objective')
                require(m['objective_vector']==(v if r['features']['minimize_vehicles'] else [v[0],v[2]]), 'objective vector mismatch')
                require(type(m['evaluations']) is int and 0<=m['evaluations']<=cap*u//4 and m['stop_reason']!='safety_timeout' and math.isfinite(m['algorithm_seconds']) and m['algorithm_seconds']>=0, 'invalid sweep budget')


def ordered(rows, salt):
    return sorted(rows,key=lambda r:hashlib.sha256(f'{salt}:{r["case_id"]}'.encode()).hexdigest())


def prediction(model, row, seed):
    n=row['stops']
    s=int.from_bytes(hashlib.sha256(f'{seed}:{row["case_id"]}'.encode()).digest()[:4],'little')
    _, intervals, _=sel.posterior(model,row['features'],n,row['vehicles'],s)
    out=[]
    for a in pf.ARMS:
        for u in sel.LEVELS:
            q=intervals[f'{a}:{u}']['objective_quantiles_05_50_95']; lo,mid,hi=(v[0] for v in q)
            require(0<=lo<=mid<=hi<=n and all(math.isfinite(v) for v in (lo,mid,hi)), 'invalid posterior interval')
            y=row['measurements'][str(u)][a]['unserved_count']
            out.append({'arm':a,'units':u,'actual':y,'lo':lo,'median':mid,'hi':hi})
    return out


def case_score(predictions, n):
    return max(max(p['lo']-p['actual'],p['actual']-p['hi'],0.)/n for p in predictions)


def conformal_quantile(scores):
    m=len(scores); rank=math.ceil((m+1)*(1-ALPHA))
    require(1<=rank<=m and all(math.isfinite(s) and s>=0 for s in scores), 'insufficient/invalid calibration blocks')
    return sorted(scores)[rank-1],rank


def evaluate_case(model,row,q,seed):
    n=row['stops']; items=prediction(model,row,seed)
    for p in items:
        p['cal_lo']=max(0.,p['lo']-q*n); p['cal_hi']=min(float(n),p['hi']+q*n)
    return {'case_id':row['case_id'],'stops':n,'observations':items}


def summarize(cases):
    out={}
    for label,lo,hi in [('raw','lo','hi'),('calibrated','cal_lo','cal_hi')]:
        obs=[(p,c['stops']) for c in cases for p in c['observations']]
        hits=sum(p[lo]<=p['actual']<=p[hi] for p,n in obs)
        blocks=sum(all(p[lo]<=p['actual']<=p[hi] for p in c['observations']) for c in cases)
        out[label]={'covered':hits,'observations':len(obs),'marginal_coverage':hits/len(obs),'covered_cases':blocks,'cases':len(cases),'simultaneous_case_coverage':blocks/len(cases),'mean_interval_width_fraction':sum((p[hi]-p[lo])/n for p,n in obs)/len(obs),'upper_misses':sum(p['actual']>p[hi] for p,n in obs),'lower_misses':sum(p['actual']<p[lo] for p,n in obs)}
    return out


def fit_split(rows, cap, seed, salt, cal_size):
    ranked=ordered(rows,salt); cal=ranked[:cal_size]; fit=ranked[cal_size:]
    model=sel.fit(fit,cap)
    scores=[{'case_id':r['case_id'],'score':case_score(prediction(model,r,seed),r['stops'])} for r in cal]
    q,rank=conformal_quantile([r['score'] for r in scores])
    return model,{'fit_ids':[r['case_id'] for r in fit],'calibration_ids':[r['case_id'] for r in cal],'scores':scores,'quantile':q,'rank':rank}


def calibrate(rows,cap,seed=42):
    validate_rows(rows,cap)
    ranked=ordered(rows,f'v076-outer:{seed}'); folds=[]; cases=[]
    for i in range(FOLDS):
        test=ranked[i::FOLDS]; held={r['case_id'] for r in test}
        pool=[r for r in ranked if r['case_id'] not in held]
        model,split=fit_split(pool,cap,seed,f'v076-inner:{seed}:{i}',CAL_SIZE)
        measured=[evaluate_case(model,r,split['quantile'],seed) for r in test]
        folds.append({'fold':i,**split,'test_ids':[r['case_id'] for r in test],'metrics':summarize(measured)})
        cases.extend(measured)
    model,split=fit_split(ranked,cap,seed,f'v076-final:{seed}',FINAL_CAL_SIZE)
    return {'version':VERSION,'method':'case-block split conformal; nested five-fold selector evaluation','alpha':ALPHA,'seed':seed,'cap':cap,'metrics':summarize(cases),'folds':folds,'cases':cases,'final':{**split,'model':model},'limitations':['Only unserved-count intervals calibrated; not posterior draws, objective dependence or allocation decisions.','Frozen neural rankers trained on all NA Train; selector folds are not neural cross-fitting.','Case-level exchangeability is an assumption, not established; no guarantee under geographic shift.','Nested folds are dependent descriptive evaluations; final fit uses a separate prespecified split, not all-case refit.','No validation/holdout input, no route replay or new neural training.']}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('training_dir',type=Path); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    require(not a.output.resolve().is_relative_to(a.training_dir.resolve()), 'output must be outside source run')
    require(not a.output.exists(), 'output already exists')
    rows,cap,source=load_training(a.training_dir); report=calibrate(rows,cap,source['seed']); report['source']=source; report['implementation_sha256']=sha(Path(__file__))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print(f'Wrote {a.output}: {len(rows)} cases; {report["metrics"]}')


if __name__=='__main__':
    main()
