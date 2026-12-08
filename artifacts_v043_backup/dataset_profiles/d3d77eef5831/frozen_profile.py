"""v0.4.2 inventory of every pinned manifest row; no solver, no dataset mutation.
Raw data features are measured before attempting the supported v0.4 conversion.
"""
import csv, gzip, hashlib, io, json, math, os, re, subprocess, tempfile, traceback, uuid
from collections import Counter
from pathlib import Path
from app import journal, fleet_schema
from app.preflight import schema_errors, feasibility, raw_audit
from scripts.import_routific import REPO, ATTR, TYPES, convert, region_of, fetch

DEFAULT_REVISION='ab0f89e0b24c00d5888379c8bdf81e4626b3bf6c'
OBJECTIVE={
 'id':'B-lex-v1-draft','status':'PROPOSED_NOT_IMPLEMENTED',
 'decision_variables':'Each visit assigned to exactly one feasible route or marked unserved; each vehicle at most one route.',
 'hard_constraints':['no duplicate visits','vehicle capacity per dimension','time windows and service duration','shift endpoints and horizon','fleet availability'],
 'ranking_if_minimize_vehicles_true':['unserved_count','used_vehicle_count','total_travel_seconds'],
 'ranking_if_minimize_vehicles_false':['unserved_count','total_travel_seconds'],
 'comparison':'lexicographic minimization, not arbitrary weighted sums; no tradeoff of one unserved stop for travel improvement',
 'not_equivalent_to':'Routific proprietary scoring or observed operational outcomes; equal visit priorities are an assumption',
 'current_solver':'unchanged all visits mandatory / travel only. Gate 0 still blocks incompatible input.',
 'acceptance_tests':['independent verifier partitions served/unserved exactly','hard constraints hold on served routes','one fewer unserved wins regardless of travel','fleet preference only when source flag true','same objective for OR, NN reward, acceptance and reference','all-served infeasibility is not infeasibility of optional-visit problem'],
 'approval':'Human review required before changing objective or frozen evaluation protocol.'}

def atomic(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)); tmp.replace(path)

def read(path): return json.loads(Path(path).read_text())
def append(path,obj):
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
def profile_dir(root,pid):
    if not re.fullmatch('[0-9a-f]{12}',pid): raise ValueError('invalid profile id')
    return Path(root)/'dataset_profiles'/pid

def numeric_values(x):
    if x is None: return []
    if isinstance(x,dict): return [v for y in x.values() for v in numeric_values(y)]
    if type(x) in (int,float) and math.isfinite(x): return [x]
    raise ValueError('non-numeric demand/capacity')

def bucket(n): return '1–49' if n<50 else '50–99' if n<100 else '100–200' if n<=200 else '201+'

def inspect_legacy(raw,row,revision,digest,blob):
    """Inventory metadata even if normalization is unsupported; preserve failure reasons."""
    v=raw['vehicles']; xs=raw['visits']; n=len(xs)
    if not isinstance(v,list) or not isinstance(xs,list): raise ValueError('fleet/visits must be lists')
    try: region=region_of(raw)
    except (ValueError,KeyError,IndexError,TypeError): region='OTHER_OR_MIXED'
    demands=[numeric_values(x.get('demand')) for x in xs]
    capacities=[numeric_values(x.get('capacity')) for x in v]
    shifts=[x['shift_end_time']-x['shift_start_time'] for x in v if x.get('shift_end_time') is not None and x.get('shift_start_time') is not None]
    windows=[w for x in xs for w in (x.get('time_windows') or [])]
    widths=[w['end']-w['start'] for w in windows if w.get('end') is not None and w.get('start') is not None]
    def stats(a): return {'min':min(a),'max':max(a),'mean':sum(a)/len(a)} if a else None
    r={'case_id':row['name'],'manifest_type':row['type'],'manifest_stops':int(row['num_visits']),'raw_type':raw.get('type'),'region':region,'stops':n,'size_band':bucket(n),'vehicles':len(v),
       'positive_demand_visits':sum(any(y>0 for y in x) for x in demands),'demand_field_visits':sum(x.get('demand') is not None and x.get('demand')!={} for x in xs),
       'capacity_defined_vehicles':sum(bool(x) for x in capacities),'positive_capacity_vehicles':sum(any(y>0 for y in x) for x in capacities),'multi_dimension_capacity':any(isinstance(x.get('capacity'),dict) and len(x['capacity'])>1 for x in v),
       'time_window_visits':sum(bool(x.get('time_windows')) for x in xs),'multiple_window_visits':sum(len(x.get('time_windows') or [])>1 for x in xs), 'precedence_visits':sum(x.get('precedence') is not None for x in xs),
       'finite_shift_vehicles':len(shifts),'shift_seconds':stats(shifts),'window_width_seconds':stats(widths),'service_seconds':sum(x['duration'] for x in xs),'minimize_vehicles':raw.get('minimize_vehicles'),
       'raw_sha256':digest,'revision':revision,'source_url':f'{REPO}/blob/{revision}/datasets/public-benchmark/{row["type"]}/{row["name"]}.json.gz',
       'raw_status':'READ','conversion_status':'NOT_ATTEMPTED','source_status':'NOT_CHECKED','feasibility_status':'NOT_CHECKED','proofs':[],'normalized_positive_demand_visits':None,'capacity_utilization':None,'reason':None}
    if raw.get('name')!=row['name'] or raw.get('type')!=row['type'] or n!=r['manifest_stops']:
        r.update(conversion_status='SEMANTIC_MISMATCH',reason='manifest vs raw identity/type/count mismatch'); return r
    if region not in ('NA','EU') or not 1<=n<=200 or raw.get('type') not in TYPES:
        r.update(conversion_status='OUTSIDE_CURRENT_SCOPE',reason='region/type/size outside v0.4 solver contract (not absent from inventory)'); return r
    try: p=convert(raw,region)
    except (ValueError,TypeError,KeyError,IndexError,AssertionError,ArithmeticError) as e:
        r.update(conversion_status='UNSUPPORTED_OR_INVALID',reason=str(e) or type(e).__name__); return r
    errors=schema_errors(p)
    if errors: r.update(conversion_status='SCHEMA_INVALID',reason='; '.join(errors)); return r
    p['provenance'].update(raw_sha256=digest,revision=revision,source_url=r['source_url'])
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/f'{digest}.json.gz').write_bytes(blob); audit=raw_audit(p,d)
    f=feasibility(p); normalized=sum(x['demand']>0 for x in p['nodes'][1:]); cap_defined=r['positive_capacity_vehicles']==len(v) and bool(v)
    r.update(conversion_status='CONVERTED',source_status=audit['status'],source_audit=audit,feasibility_status=f['status'],proofs=f['proofs'],bounds=f['bounds'],normalized_positive_demand_visits=normalized,normalized_vehicles=p['vehicles'],normalized_horizon=p['horizon'],capacity_utilization=sum(x['demand'] for x in p['nodes'][1:])/(p['capacity']*p['vehicles']) if cap_defined else None,
       demand_positive_count_difference=normalized-r['positive_demand_visits'],reason=audit.get('reason'))
    return r

def inspect_raw(raw,row,revision,digest,blob,representation_dir=None):
    # Legacy profile remains a comparator, never a prerequisite for new schema.
    try: r=inspect_legacy(raw,row,revision,digest,blob)
    except Exception as e:
        r={'case_id':row['name'],'manifest_type':row['type'],'raw_type':raw.get('type'),'region':'OTHER_OR_MIXED','stops':len(raw.get('visits',[])),'size_band':bucket(len(raw.get('visits',[]))), 'vehicles':len(raw.get('vehicles',[])), 'positive_demand_visits':0,'capacity_defined_vehicles':0,'positive_capacity_vehicles':0,'time_window_visits':0,'finite_shift_vehicles':0,'window_width_seconds':None,'shift_seconds':None,'minimize_vehicles':raw.get('minimize_vehicles'),'raw_status':'READ','conversion_status':'LEGACY_INSPECTION_ERROR','source_status':'NOT_CHECKED','feasibility_status':'NOT_CHECKED','capacity_utilization':None,'reason':str(e) or type(e).__name__,'raw_sha256':digest,'revision':revision}
        try:r['region']=region_of(raw)
        except Exception:pass
    try:
        normalized, report=fleet_schema.analyze(raw)
        if raw.get('name')!=row['name'] or raw.get('type')!=row['type'] or len(raw['visits'])!=int(row['num_visits']):
            report.update(fleet_schema_status='SEMANTIC_MISMATCH',fleet_model_candidate=False,fleet_mapping_mismatches=['manifest identity/type/count'])
        r.update(report)
        r.setdefault('source_url',f'{REPO}/blob/{revision}/datasets/public-benchmark/{row["type"]}/{row["name"]}.json.gz')
        if r['fleet_schema_status']=='PRESERVED' and representation_dir is not None:
            # Full normalized matrix stored once, compressed; no huge in-memory ZIP export.
            target=Path(representation_dir)/(row['name']+'.json.gz'); tmp=target.with_suffix('.tmp')
            normalized['provenance']={'raw_sha256':digest,'revision':revision,'source_url':r.get('source_url'),'attribution':ATTR}
            with gzip.open(tmp,'wt',encoding='utf-8',compresslevel=1) as f: f.write(json.dumps(normalized,ensure_ascii=False,separators=(',',':'),allow_nan=False))
            tmp.replace(target);r['fleet_artifact']='fleet_cases/'+target.name
            with target.open('rb') as f:r['fleet_artifact_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
            r['fleet_artifact_bytes']=target.stat().st_size
    except Exception as e:
        r.update(fleet_schema_status='SCHEMA_INVALID_OR_ANALYSIS_ERROR',fleet_schema_errors=[str(e) or type(e).__name__],fleet_model_candidate=False,fleet_execution_ready=False,fleet_feasibility_status='NOT_CHECKED')
    return r

def fleet_summary(rows,revision,manifest_hash):
    baseline=read(Path(__file__).with_name('profile_baseline.json')); old={r['case_id']:r for r in baseline['rows']}; paired=[]
    for r in rows:
        prev=old.get(r.get('case_id'))
        if revision==baseline['revision'] and prev and r.get('raw_sha256')==prev['raw_sha256']:
            paired.append({'case_id':r['case_id'],'old_conversion_status':prev['conversion_status'],'old_reason':prev['reason'],'new_schema_status':r.get('fleet_schema_status'),'old_positive_demand':prev['normalized_positive_demand_visits'],'new_positive_demand':r.get('positive_demand_preserved'),'raw_positive_demand':prev['positive_demand_visits'],'old_utilization':prev['capacity_utilization'],'new_utilization':r.get('raw_capacity_utilization')})
    preserved=[r for r in rows if r.get('fleet_schema_status')=='PRESERVED']; cand=[r for r in preserved if r.get('fleet_model_candidate') and r.get('region') in ('NA','EU') and r.get('raw_type') in ('cvrp','cvrptw')]
    pools={reg:[r['case_id'] for r in cand if r['region']==reg] for reg in ('NA','EU')}
    return {'schema_version':fleet_schema.VERSION,'status_counts':count_by(rows,['fleet_schema_status']),'heterogeneous_preserved':sum(bool(r.get('heterogeneous_fleet')) for r in preserved),'preserved_cases':len(preserved),'raw_capacity_utilization_known':sum(r.get('raw_capacity_utilization') is not None for r in rows),'capacity_semantics':count_by(preserved,['region','capacity_semantics']),'raw_capacity_pressure':count_by([r|{'band':'unknown' if r.get('raw_capacity_utilization') is None else '<=0.5' if r['raw_capacity_utilization']<=.5 else '0.5–0.8' if r['raw_capacity_utilization']<=.8 else '0.8–1.0' if r['raw_capacity_utilization']<=1 else '>1.0'} for r in preserved],['region','band']),'feasibility':count_by(preserved,['region','fleet_feasibility_status']),'future_objective_B_model_candidates':pools,'execution_ready_cases':0,'fleet_artifact_bytes':sum(r.get('fleet_artifact_bytes',0) for r in rows),'baseline_profile_id':baseline['profile_id'],'baseline_archive_sha256':baseline['archive_sha256'],'same_manifest':manifest_hash==baseline['manifest_sha256'],'paired_raw_hash_count':len(paired),'legacy_heterogeneous_rejections_now_preserved':sum(x['old_reason']=='heterogeneous fleet' and x['new_schema_status']=='PRESERVED' for x in paired),'prior_demand_loss_now_preserved': [x['case_id'] for x in paired if x['old_positive_demand'] is not None and x['old_positive_demand']!=x['raw_positive_demand'] and x['new_positive_demand']==x['raw_positive_demand']],'paired_cases':paired,'note':'Representation only; no fleet-v2 solver/NN/verifier. Future candidates are not execution-ready or a selected split. Aggregate necessary conditions assume one delivery route per vehicle; missing capacity dimensions remain unknown. No 200-stop cap for fleet-v2 profiling.'}

def count_by(rows,fields):
    c=Counter(tuple(str(r.get(f,'UNKNOWN')) for f in fields) for r in rows)
    return [dict(zip(fields,key))|{'count':v} for key,v in sorted(c.items())]

def eligible(r):
    return (r.get('raw_status')=='READ' and r.get('region') in ('NA','EU') and r.get('raw_type') in ('cvrp','cvrptw') and r.get('source_status')=='SOURCE_REPLAY_PASS' and (r.get('normalized_positive_demand_visits') or 0)>0 and (r.get('normalized_vehicles') or 0)>1 and r.get('positive_capacity_vehicles')==r.get('vehicles') and r.get('demand_positive_count_difference')==0 and r.get('capacity_utilization') is not None)

def proposal(rows,complete,exposed):
    b=[r for r in rows if eligible(r)]; a=[r for r in b if r['feasibility_status']=='FEASIBILITY_UNKNOWN']; a_exact=[r for r in a if r['minimize_vehicles'] is False]
    def pools(rs):
        return {k:[r['case_id'] for r in rs if r['region']==k] for k in ('NA','EU')}
    fresh=[r for r in b if r['case_id'] not in exposed]
    groups={}
    for r in fresh:
        # Match type, size, source objective flag and capacity pressure (coarse descriptive bins).
        u=r['capacity_utilization']; band='<=0.5' if u<=.5 else '0.5–0.8' if u<=.8 else '0.8–1.0' if u<=1 else '>1.0'
        key=(r['raw_type'],r['size_band'],str(r['minimize_vehicles']),band)
        groups.setdefault(key,{'NA':[],'EU':[]})[r['region']].append(r['case_id'])
    matched=[{'type':k[0],'size_band':k[1],'fleet_objective':k[2],'capacity_pressure':k[3],**{reg:sorted(ids) for reg,ids in g.items()}} for k,g in sorted(groups.items()) if g['NA'] and g['EU']]
    return {'status':'REVIEW_REQUIRED' if complete else 'PARTIAL_INVENTORY_NOT_READY','objective':OBJECTIVE['id'],'no_split_written':True,
      'objective_B_candidate_pool':pools(b),'all_served_necessary_checks_pool':pools(a),'current_travel_only_no_fleet_flag_pool':pools(a_exact),'fresh_B_candidate_pool':pools(fresh), 'prior_exposure_ids':sorted(exposed),'matched_candidate_strata':matched,
      'notes':['B pool includes proven all-served-infeasible cases because B permits unserved; not certification of feasibility or implementation readiness.','A pool passed necessary checks only; OR witness and objective acknowledgment still needed.','Prior exposure excludes known cases only; full blind holdout needs separate governance.','Review matched strata, fix quotas and seed before selection; no model scores used.','If insufficient cases, report shortage; do not invent demand or relax constraints.'],
      'next_direction':('Review fleet-v2 preservation and unknown semantics; extend OR and independent verifier in v0.4.3 before selecting a split.' if complete else 'Resolve missing raw files and repeat pinned full inventory before selecting data.')}

def summarize(rows,total,revision,manifest_hash,exposed):
    raw=[r for r in rows if r.get('raw_status')=='READ']; conv=[r for r in raw if r.get('conversion_status')=='CONVERTED']; complete=len(rows)==total and total>0 and len(raw)==total
    return {'revision':revision,'manifest_sha256':manifest_hash,'manifest_rows':total,'processed_rows':len(rows),'raw_read_rows':len(raw),'raw_error_rows':len(rows)-len(raw),'coverage_complete':complete,
     'distributions':{'manifest_type':count_by(rows,['manifest_type']),'region':count_by(raw,['region']),'region_type':count_by(raw,['region','raw_type']),'region_size':count_by(raw,['region','size_band']),'conversion':count_by(raw,['region','conversion_status']),'feasibility':count_by(raw,['region','feasibility_status']),'objective':count_by(raw,['region','minimize_vehicles']), 'raw_source':count_by(raw,['source_status']), 'capacity_utilization':count_by([r|{'utilization_band':('unknown' if r['capacity_utilization'] is None else '<=0.5' if r['capacity_utilization']<=.5 else '0.5–0.8' if r['capacity_utilization']<=.8 else '0.8–1.0' if r['capacity_utilization']<=1 else '>1.0')} for r in raw],['region','utilization_band']), 'mean_time_window_width':count_by([r|{'width_band':('no finite window' if r['window_width_seconds'] is None else '<=1h' if r['window_width_seconds']['mean']<=3600 else '1–4h' if r['window_width_seconds']['mean']<=14400 else '>4h')} for r in raw],['region','width_band']), 'mean_shift_duration':count_by([r|{'shift_band':('no finite shift' if r['shift_seconds'] is None else '<=4h' if r['shift_seconds']['mean']<=14400 else '4–8h' if r['shift_seconds']['mean']<=28800 else '>8h')} for r in raw],['region','shift_band'])},
     'constraints_by_region':[{'region':reg,'cases':len(rs),'positive_demand_cases':sum(r['positive_demand_visits']>0 for r in rs),'multi_vehicle_cases':sum(r['vehicles']>1 for r in rs),'capacity_defined_cases':sum(r['capacity_defined_vehicles']>0 for r in rs),'time_window_cases':sum(r['time_window_visits']>0 for r in rs),'finite_shift_cases':sum(r['finite_shift_vehicles']>0 for r in rs),'both_demand_and_multi_vehicle':sum(r['positive_demand_visits']>0 and r['vehicles']>1 for r in rs)} for reg in ('NA','EU','OTHER_OR_MIXED') for rs in [[r for r in raw if r['region']==reg]]],
     'normalized_demand_count_mismatches':[r['case_id'] for r in conv if r['demand_positive_count_difference']!=0], 'selection':proposal(rows,complete,exposed),'fleet_v2':fleet_summary(rows,revision,manifest_hash),'note':'Raw inventory covers manifest rows, not verified operational truth. Region is geomasked bounding-box heuristic. Legacy distributions and candidate pools are retained for comparison; fleet-v2 has no legacy 200-stop or region cap. Necessary checks do not prove feasibility.'}

def exposure(root,data_dir):
    ids=set()
    def scan(d):
        if isinstance(d,dict):
            for k,v in d.items():
                if k in ('id','case_id') and isinstance(v,str) and re.fullmatch(r'pb-\d+',v): ids.add(v)
                else: scan(v)
        elif isinstance(d,list):
            for x in d: scan(x)
    for p in [Path(data_dir)/'real/dataset.json',*Path(root).glob('*/gate0_inputs.json'),*Path(root).glob('*/dataset_manifest.json')]:
        if p.is_file():
            try: scan(read(p))
            except (OSError,ValueError): pass
    for e in journal.events(root):
        if not e['kind'].startswith('profile_'): scan(e['payload'])
    # Known earlier runs, including v0.4 uploaded evidence; never infer unexposed is blind.
    ids.update(('pb-0187','pb-0257','pb-0251','pb-0155','pb-0126','pb-0065','pb-0159','pb-0137'))
    return ids

def run_profile(root,data_dir,pid,revision=DEFAULT_REVISION,repo=None,*,getter=None):
    folder=profile_dir(root,pid); folder.mkdir(parents=True,exist_ok=True); fleet_dir=folder/'fleet_cases'; fleet_dir.mkdir(exist_ok=True)
    log=lambda kind,payload:journal.append(root,kind,payload,run_id=pid)
    status=lambda **kw:atomic(folder/'status.json',{'profile_id':pid,'version':journal.VERSION,**kw})
    try:
        if not re.fullmatch('[0-9a-f]{40}',revision): raise ValueError('Pinned 40-character git revision required')
        journal.initialize(root); log('profile_started',{'revision':revision,'purpose':'Heterogeneous fleet preservation audit; compare v0.4.1; no solver or split mutation','objective':OBJECTIVE['id'],'source':journal.source_manifest()})
        atomic(folder/'objective_analysis.json',OBJECTIVE); (folder/'frozen_profile.py').write_bytes(Path(__file__).read_bytes()); (folder/'frozen_fleet_schema.py').write_bytes(Path(fleet_schema.__file__).read_bytes())
        status(phase='fetching_manifest',done=False,processed_rows=0)
        if getter is not None: get=getter
        elif repo:
            commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
            if commit!=revision: raise ValueError('local checkout revision differs')
            # Read committed blobs, not mutable working tree.
            get=lambda rel:subprocess.check_output(['git','-C',str(repo),'show',revision+':datasets/public-benchmark/'+rel])
        else:
            prefix=f'https://raw.githubusercontent.com/routific/route-quality-benchmark/{revision}/datasets/public-benchmark/'
            get=lambda rel:fetch(prefix+rel)
        manifest=get('manifest.csv'); (folder/'source_manifest.csv').write_bytes(manifest); mh=hashlib.sha256(manifest).hexdigest()
        rows=list(csv.DictReader(io.StringIO(manifest.decode('utf-8-sig')))); seen=set(); records=[]; exposed=exposure(root,data_dir)
        if not rows: raise ValueError('empty manifest')
        log('profile_manifest',{'rows':len(rows),'sha256':mh,'revision':revision,'attribution':ATTR})
        for i,row in enumerate(rows,1):
            base={'case_id':row.get('name'),'manifest_type':row.get('type'),'manifest_stops':row.get('num_visits'),'manifest_row':i,'raw_status':'ERROR','region':'UNKNOWN'}
            try:
                name,typ=row['name'],row['type']; rel=f'{typ}/{name}.json.gz'
                if not re.fullmatch(r'pb-\d+',name) or not re.fullmatch(r'[a-zA-Z0-9_-]+',typ) or name in seen: raise ValueError('invalid/duplicate manifest identity')
                seen.add(name); blob=get(rel); digest=hashlib.sha256(blob).hexdigest(); raw=json.loads(gzip.decompress(blob)); r=inspect_raw(raw,row,revision,digest,blob,fleet_dir)|{'manifest_row':i}
            except Exception as e: r=base|{'reason':str(e) or type(e).__name__,'conversion_status':'NOT_CHECKED','feasibility_status':'NOT_CHECKED'}
            records.append(r); append(folder/'schema_audit.jsonl',r)
            log('profile_case', {k:r.get(k) for k in ('manifest_row','case_id','region','raw_status','conversion_status','source_status','feasibility_status','positive_demand_visits','vehicles','reason','fleet_schema_status','fleet_schema_errors','fleet_mapping_mismatches','fleet_feasibility_status','fleet_proofs','raw_capacity_utilization','positive_demand_preserved','fleet_artifact_sha256','fleet_execution_ready')})
            status(phase='profiling',done=False,processed_rows=i,manifest_rows=len(rows),last_case=r['case_id'],raw_errors=sum(x['raw_status']!='READ' for x in records),fleet_preserved=sum(x.get('fleet_schema_status')=='PRESERVED' for x in records),fleet_errors=sum(x.get('fleet_schema_status','NOT_CHECKED')!='PRESERVED' for x in records))
        result=summarize(records,len(rows),revision,mh,exposed); atomic(folder/'dataset_profile.json',result); atomic(folder/'constraint_distribution.json',{'distributions':result['distributions'],'constraints_by_region':result['constraints_by_region']}); atomic(folder/'feasibility_report.json',[{k:r.get(k) for k in ('case_id','region','feasibility_status','proofs','bounds','reason','fleet_feasibility_status','fleet_proofs','capacity_by_dimension')} for r in records]); atomic(folder/'selection_proposal.json',result['selection']); atomic(folder/'fleet_schema_report.json',result['fleet_v2']); atomic(folder/'version_comparison.json',{k:v for k,v in result['fleet_v2'].items() if k.startswith('baseline_') or k in ('same_manifest','paired_raw_hash_count','legacy_heterogeneous_rejections_now_preserved','prior_demand_loss_now_preserved','paired_cases')})
        fields=sorted({k for r in records for k in r})
        with (folder/'case_inventory.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in records)
        phase='complete' if result['coverage_complete'] else 'partial'
        (folder/'review.md').write_text('# Dataset profiling — human review pending\n\n'+f'Revision: {revision}\nCoverage: {result["raw_read_rows"]}/{len(rows)}\n\n'+result['selection']['next_direction']+'\n\nObjective B is a proposal only. See selection_proposal.json; no split or solver changed.\n',encoding='utf-8')
        log('profile_finished',{'phase':phase,'coverage_complete':result['coverage_complete'],'raw_read_rows':result['raw_read_rows'],'manifest_rows':len(rows),'constraints_by_region':result['constraints_by_region'],'selection_pool_counts':{k:{reg:len(ids) for reg,ids in result['selection'][k].items()} for k in ('objective_B_candidate_pool','all_served_necessary_checks_pool','fresh_B_candidate_pool')},'next_direction':result['selection']['next_direction'],'fleet_v2':{k:v for k,v in result['fleet_v2'].items() if k!='paired_cases'},'human_review':'pending'})
        status(phase=phase,done=True,processed_rows=len(rows),manifest_rows=len(rows),raw_errors=result['raw_error_rows'],fleet_preserved=result['fleet_v2']['preserved_cases'],fleet_errors=len(records)-result['fleet_v2']['preserved_cases']); return result
    except Exception as e:
        (folder/'traceback.txt').write_text(traceback.format_exc()); log('profile_failed',{'error':str(e),'next_direction':'Inspect traceback; repeat inventory without modifying dataset.'}); status(phase='failed',done=True,error=str(e)); raise

def recover(root):
    for path in (Path(root)/'dataset_profiles').glob('*/status.json'):
        s=read(path)
        if not s.get('done'):
            journal.append(root,'profile_interrupted',{'last_status':s,'next_direction':'Start a new profile; partial case evidence retained.'},run_id=path.parent.name,key='profile-interrupted:'+path.parent.name)
            atomic(path,s|{'done':True,'phase':'interrupted'})
