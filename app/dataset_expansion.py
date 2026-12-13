"""v0.7.9: read-only dataset expansion audit; no new cohort freeze or search."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from app import fleet_schema, fleet_or

VERSION = '0.7.9'
BASE = Path(__file__).with_name('profile_baseline.json')
FLEET_BASE = Path(__file__).with_name('fleet_baseline_v042.json')
SAMPLE = 64


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def summarize_graph(p):
    """Bounded, deterministic sample of visit-location directed subgraph, not a GNN."""
    visits = p['visits']; fleet = p['fleet']; matrix = p['travel_seconds']
    locs = sorted({v['location'] for v in visits})
    k = min(SAMPLE, len(locs))
    ids = [locs[i*(len(locs)-1)//(k-1)] for i in range(k)] if k > 1 else locs
    edges = [matrix[i][j] for i in ids for j in ids if i != j]
    asym_num = sum(abs(matrix[i][j]-matrix[j][i]) for i in ids for j in ids if i < j)
    asym_den = sum(matrix[i][j]+matrix[j][i] for i in ids for j in ids if i < j)
    nearest = [min(matrix[i][j] for j in ids if j != i) for i in ids] if k > 1 else []
    windows = [w['end']-w['start'] for v in visits for w in (v.get('time_windows') or []) if w.get('start') is not None and w.get('end') is not None]
    shifts = [v['shift_end_time']-v['shift_start_time'] for v in fleet if v.get('shift_end_time') is not None]
    endpoints = {v[key] for v in fleet for key in ('start_location','end_location') if v.get(key) is not None}
    depot = [min(matrix[d][i] for d in endpoints) for i in ids] if endpoints else []
    return {'unique_visit_locations':len(locs),'sampled_locations':k,
            'mean_directed_travel_seconds':statistics.mean(edges) if edges else None,
            'median_directed_travel_seconds':statistics.median(edges) if edges else None,
            'median_nearest_out_seconds':statistics.median(nearest) if nearest else None,
            'directed_asymmetry':asym_num/asym_den if asym_den else None,
            'median_endpoint_to_visit_seconds':statistics.median(depot) if depot else None,
            'distinct_vehicle_endpoints':len(endpoints),
            'window_fraction':sum(bool(v.get('time_windows')) for v in visits)/len(visits),
            'median_finite_window_seconds':statistics.median(windows) if windows else None,
            'median_finite_shift_seconds':statistics.median(shifts) if shifts else None}


def classify(r, supported):
    reasons=[]
    if r.get('fleet_schema_status')!='PRESERVED':
        return ['SCHEMA_NOT_PRESERVED']
    if r.get('region') not in ('NA','EU'): reasons.append('REGION_OUTSIDE_OLD_SCOPE')
    if r.get('raw_type') not in ('cvrp','cvrptw'): reasons.append('TYPE_OUTSIDE_OLD_SCOPE')
    if r.get('vehicles',0)<=1: reasons.append('SINGLE_VEHICLE')
    if not r.get('positive_demand_preserved'): reasons.append('NO_POSITIVE_DEMAND')
    if r.get('raw_capacity_utilization') is None:
        reasons.append('CAPACITY_'+str(r.get('capacity_semantics','UNKNOWN')))
    features=r.get('fleet_features') or {}
    if features.get('multiple_windows'): reasons.append('MULTIPLE_WINDOWS')
    if features.get('precedence'): reasons.append('PRECEDENCE')
    if r.get('unmodeled_fields'): reasons.append('UNMODELED_FIELDS')
    if not supported: reasons.append('OR_ADAPTER_REJECTED')
    if not r.get('fleet_model_candidate') and not reasons: reasons.append('OTHER_PROFILE_FILTER')
    # A geographic/type reason must not hide a failed original candidate predicate.
    if not r.get('fleet_model_candidate') and set(reasons)<= {'REGION_OUTSIDE_OLD_SCOPE','TYPE_OUTSIDE_OLD_SCOPE'}:
        reasons.append('OTHER_PROFILE_FILTER')
    return reasons


def groups(rows, key):
    found=defaultdict(list)
    for r in rows:
        if r.get(key): found[r[key]].append(r['case_id'])
    return [sorted(ids) for _,ids in sorted(found.items()) if len(ids)>1]


def coarse_signature(row):
    """Screening only: equal counts and rounded aggregate descriptors; not duplicate proof."""
    g=row.get('graph')
    if g is None: return None
    def bucket(v, step):
        return None if v is None else round(v/step)
    return digest([row['raw_type'],row['stops'],row['vehicles'],g['unique_visit_locations'],
                   bucket(row.get('raw_capacity_utilization'),.1),
                   bucket(g['mean_directed_travel_seconds'],60),
                   bucket(g['median_nearest_out_seconds'],30),
                   bucket(g['directed_asymmetry'],.05),
                   bucket(g['window_fraction'],.1),
                   bucket(g['median_finite_window_seconds'],300)])


def build_report(rows, frozen):
    original={r['case_id']:r['split'] for r in frozen['rows'] if r['disposition']=='INCLUDED'}
    exact={k:groups(rows,k) for k in ('raw_sha256','canonical_sha256','name_free_sha256')}
    duplicate_ids={cid for g in exact.values() for ids in g for cid in ids}
    near=groups(rows,'coarse_signature')
    for r in rows:
        cid=r['case_id']; r['old_split']=original.get(cid)
        if cid in original:
            r['category']='OLD_INCLUDED'
        elif cid in duplicate_ids:
            r['category']='DUPLICATE_REVIEW'
        elif not r['reasons']:
            r['category']='SAME_CONTRACT_CANDIDATE'
        elif r['reasons']==['REGION_OUTSIDE_OLD_SCOPE']:
            r['category']='REGION_EXTENSION_REVIEW'
        else:
            r['category']='CONTRACT_EXTENSION_REVIEW'
    counts=Counter(r['category'] for r in rows)
    strict={reg:sorted(r['case_id'] for r in rows if r['category']=='SAME_CONTRACT_CANDIDATE' and r['region']==reg) for reg in ('NA','EU')}
    old_train=sum(s=='na_train' for s in original.values())
    # No selection from EU or other regions in the primary scenario.
    scenarios={'keep_existing_splits':{'old_train':old_train,'additional_na_candidates':len(strict['NA']),
                'max_train_before_new_validation_and_solver_audit':old_train+len(strict['NA'])},
               'eu_development_alternative':{'old_train':old_train,'available_exposed_eu':sum(s=='eu_holdout' for s in original.values()),
                'requires_new_manifest':True,'not_independent_test':True}}
    return {'version':VERSION,'status':'REVIEW_REQUIRED_NOT_FROZEN','counts':dict(counts),
            'regions':dict(Counter(r['region'] for r in rows)),
            'region_by_category':{c:dict(Counter(r['region'] for r in rows if r['category']==c)) for c in sorted(counts)},
            'exclusion_reasons_nonexclusive':dict(Counter(x for r in rows if r['case_id'] not in original for x in r['reasons'])),
            'old_splits':dict(Counter(original.values())),'strict_candidates':strict,
            'region_extension_candidates':sorted(r['case_id'] for r in rows if r['category']=='REGION_EXTENSION_REVIEW'),
            'exact_duplicate_groups':exact,'coarse_similarity_review_groups':near,
            'expansion_scenarios':scenarios,'rows':rows,
            'limitations':['Read-only audit of pinned previously exposed source. No claim of new independent customers.',
                           'OR adapter support is a static check, not a successful solve, NN compatibility or verified route.',
                           'No automatic relaxation of missing capacities, unknown fields, precedence or multiple windows.',
                           'Graph descriptors use at most 64 sampled visit locations; not graph embeddings or permutation-invariant full-graph statistics.',
                           'Coarse similarity is a screening heuristic; it can miss near duplicates and produce false positives.',
                           'No cohort assignment, training, solver execution, or replacement of the frozen manifest.']}


def audit(profile, frozen_path, base=None, fleet_base=None):
    profile=Path(profile); frozen_path=Path(frozen_path)
    base=read(BASE) if base is None else base
    fleet_base=read(FLEET_BASE) if fleet_base is None else fleet_base
    status=read(profile/'status.json'); summary=read(profile/'dataset_profile.json')
    frozen=read(frozen_path); old_hash=frozen['manifest_sha256_self']
    require(digest({k:v for k,v in frozen.items() if k!='manifest_sha256_self'})==old_hash,'frozen manifest digest mismatch')
    require(status.get('phase')=='complete' and status.get('done') is True and summary.get('coverage_complete') is True,'complete source profile required')
    revision=base['revision']; mh=base['manifest_sha256']
    require(revision==fleet_base['revision']==frozen['revision']==summary['revision'],'pinned revision mismatch')
    require(mh==fleet_base['manifest_sha256']==frozen['manifest_sha256']==summary['manifest_sha256']==sha(profile/'source_manifest.csv'),'source manifest mismatch')
    source=list(csv.DictReader(io.StringIO((profile/'source_manifest.csv').read_text(encoding='utf-8-sig'))))
    records=[json.loads(l) for l in (profile/'schema_audit.jsonl').read_text().splitlines() if l.strip()]
    ids=[r['name'] for r in source]; old={r['case_id']:r for r in base['rows']}; fb={r['case_id']:r for r in fleet_base['rows']}
    require(len(ids)==len(set(ids))==len(records)==len(old)==summary['manifest_rows']==summary['raw_read_rows'] and set(ids)==set(old),'inventory incomplete or duplicate')
    require([r['case_id'] for r in records]==ids,'profile order/identity mismatch')
    require(all(re.fullmatch(r'pb-\d+',cid) for cid in ids),'invalid case ID')
    frozen_rows={r['case_id']:r for r in frozen['rows']}
    require(len(frozen_rows)==len(frozen['rows']) and set(frozen_rows)==set(fb) and set(fb)<=set(old),'frozen baseline inventory mismatch')
    for s,ss in frozen['splits'].items():
        require(len(ss)==len(set(ss)) and set(ss)=={cid for cid,r in frozen_rows.items() if r['split']==s and r['disposition']=='INCLUDED'},'frozen partition mismatch')
    out=[]
    for src,r in zip(source,records):
        cid=r['case_id']
        require(r['raw_status']=='READ' and r['raw_sha256']==old[cid]['raw_sha256'] and r['revision']==revision,'raw provenance mismatch: '+cid)
        require(r['manifest_type']==src['type'] and r['manifest_stops']==int(src['num_visits']),'manifest metadata mismatch: '+cid)
        item={k:r.get(k) for k in ('case_id','region','raw_type','stops','vehicles','raw_sha256','raw_capacity_utilization','capacity_semantics','fleet_schema_status','fleet_feasibility_status','fleet_features','unmodeled_fields','fleet_model_candidate','fleet_type_count','capacity_dimension_count','positive_demand_preserved')}
        item['graph']=None; supported=False
        if r.get('fleet_schema_status')=='PRESERVED':
            path=profile/'fleet_cases'/f'{cid}.json.gz'
            require(sha(path)==r['fleet_artifact_sha256'],'artifact hash mismatch: '+cid)
            with gzip.open(path,'rt',encoding='utf-8') as f:p=json.load(f)
            provenance=p.get('provenance',{})
            require(p['schema_version']==fleet_schema.VERSION and p['case_id']==cid and p['problem_type']==src['type'] and len(p['visits'])==int(src['num_visits'])==r['stops'] and len(p['fleet'])==r['vehicles'],'normalized identity mismatch: '+cid)
            require(provenance.get('raw_sha256')==r['raw_sha256'] and provenance.get('revision')==revision,'normalized provenance mismatch: '+cid)
            raw=fleet_schema.restore(p); canonical=fleet_schema.digest(raw)
            require(canonical==r['fleet_source_canonical_sha256'],'canonical source mismatch: '+cid)
            if cid in fb:
                require(canonical==fb[cid]['fleet_source_canonical_sha256']==frozen_rows[cid]['fleet_source_canonical_sha256'] and r['raw_sha256']==fb[cid]['raw_sha256']==frozen_rows[cid]['raw_sha256'],'old cohort source changed: '+cid)
            item['canonical_sha256']=canonical
            raw.pop('name'); item['name_free_sha256']=fleet_schema.digest(raw)
            try:
                fleet_or.supported(p); supported=True
            except ValueError as e:item['adapter_error']=str(e)
            item['graph']=summarize_graph(p); item['artifact_sha256']=r['fleet_artifact_sha256']
            item['minimize_vehicles']=p['source_objective']['minimize_vehicles']
        elif cid in fb:
            raise ValueError('old cohort representation missing: '+cid)
        item['or_adapter_supported']=supported; item['reasons']=classify(r,supported)
        if cid in frozen_rows and frozen_rows[cid]['disposition']=='INCLUDED':
            require(not item['reasons'],'old included case no longer meets original contract: '+cid)
        item['coarse_signature']=coarse_signature(item); out.append(item)
    report=build_report(out,frozen)
    report['source']={'profile_id':status['profile_id'],'revision':revision,'manifest_sha256':mh,
                      'audit_sha256':sha(profile/'schema_audit.jsonl'),'frozen_manifest_sha256':old_hash,
                      'frozen_file_sha256':sha(frozen_path),'implementation_sha256':sha(Path(__file__))}
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile',type=Path); p.add_argument('--frozen',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(not a.output.exists() and not a.output.resolve().is_relative_to(a.profile.resolve()) and a.output.resolve()!=a.frozen.resolve(),'new output outside inputs required')
    result=audit(a.profile,a.frozen)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(f'Wrote {a.output}: {len(result["rows"])} cases; {result["counts"]}; strict candidates { {k:len(v) for k,v in result["strict_candidates"].items()} }')


if __name__=='__main__':main()
