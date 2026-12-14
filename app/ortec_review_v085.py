"""A.2b review: pinned inputs, matrix linkage screening, pre-outcome group roles."""
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from app import ortec_adapter_v085 as ad, ortec_inventory_v085 as inv
from app import dataset_expansion as de, expanded_benchmark as eb, algorithm_selector as sel

PIN_AUDIT='a41c9563318dbe0af0b0279f31fe23ed7f944eea3d34d97c2289c24f57027ece'
PIN_V3='d53ec1a7d323f9fb81caf0a66e21aa2ee8608699eef2f48e422c144625a97d87'
PIN_V1='1fe9b880c31ff7ba68eb1c98bb3cb8ce12637d04253a97719af8b090fb49d269'
NEAR_THRESHOLD=.01
require=de.require

def matrix_screen(m):
    a=np.asarray(m)
    require(a.ndim==2 and a.shape[0]==a.shape[1] and a.shape[0]>0 and
            np.issubdtype(a.dtype,np.integer) and np.all(a>=0),'matrix domain')
    a=np.asarray(a,dtype='<i8')
    flat=np.sort(a.ravel());n=len(flat)
    digest=lambda x:hashlib.sha256(np.ascontiguousarray(x,dtype='<i8').tobytes()).hexdigest()
    return {'locations':len(a),'aligned_sha256':digest(a),'sorted_sha256':digest(flat),
            'quantiles':flat[np.arange(101,dtype=np.int64)*(n-1)//100].tolist()}

def screen_pair(a,b):
    if a['locations']!=b['locations']:return None
    if a['aligned_sha256']==b['aligned_sha256']:return 'ALIGNED_MATRIX_EXACT'
    if a['sorted_sha256']==b['sorted_sha256']:return 'MATRIX_DISTRIBUTION_EXACT'
    x=np.asarray(a['quantiles'],float);y=np.asarray(b['quantiles'],float)
    den=float((x+y).sum());distance=2*float(np.abs(x-y).sum())/den if den else 0.
    if distance<=NEAR_THRESHOLD:return 'MATRIX_QUANTILE_NEAR'
    return None

def source_entries():
    return {e['path']:e for e in de.read(inv.MANIFEST)['entries'] if e['role']=='public_candidate'}

def load_external(root,row,entries):
    e=entries[row['path']]
    require(e['git_blob_sha1']==row['git_blob_sha1'],'blob pin drift')
    raw=inv.checked_bytes(root,e)
    require(hashlib.sha256(raw).hexdigest()==row['raw_sha256'],'raw source drift')
    p=inv.read_instance(raw,Path(e['path']).stem)
    require(row['case_id']=='ortec:'+Path(e['path']).stem and
            inv.describe(p)['semantic_sha256']==row['semantic_sha256'],'semantic drift')
    return p

def plan_external(rows,links,cross,unassessable,v3):
    by={r['case_id']:r for r in rows}
    require(len(by)==len(rows),'duplicate external ID')
    mapping=eb.group_map(by,links);groups=eb.buckets(by,mapping)
    bad={mapping[c] for c,r in by.items() if r['status']!='PARSED_REVIEW_REQUIRED'}
    bad.update(mapping[e['external_id']] for e in cross)
    bad.update(mapping[c] for c,r in by.items() if any(
        u['stops'] is None or u['stops']==r['customers'] for u in unassessable))
    aliases={};eligible={}
    for g,ids in sorted(groups.items()):
        if g in bad:continue
        seen={}
        for c in sorted(ids):
            key=by[c]['semantic_sha256']
            if key in seen:aliases[c]=seen[key]
            else:seen[key]=c;eligible[c]=g
    order=sorted(set(eligible.values()),key=lambda g:de.digest([ad.TASK,ad.SEED,'external-eval',g]))
    require(len(order)>=10,'too few candidate groups after screening')
    held=set(order[:max(1,round(.2*len(order)))])
    result=[]
    for c,r in sorted(by.items()):
        g=mapping[c]
        role=('quarantined' if g in bad else 'semantic_alias' if c in aliases else
              'external_evaluation' if g in held else 'external_train')
        result.append({k:r[k] for k in ('case_id','path','raw_sha256','git_blob_sha1','semantic_sha256',
                    'customers','vehicles_header','capacity')}|{'external_group_id':g,'role':role,
                    'alias_of':aliases.get(c),'task':ad.TASK})
    tr={r['case_id']:r['external_group_id'] for r in result if r['role']=='external_train'}
    ev={r['case_id']:r['external_group_id'] for r in result if r['role']=='external_evaluation'}
    require(tr and ev and not set(tr.values())&set(ev.values()),'external leakage')
    old={r['case_id']:r for r in v3['plan']['rows']}
    require(not set(by)&set(old) and not set(mapping.values())&{r['v3_group_id'] for r in old.values()},'ID collision')
    folds=[]
    for f in v3['plan']['folds']:
        baseline=set(f['nested_fit_ids']['all_new_groups'])
        blocked=set(f['test_ids'])|set(f['calibration_dependence_ids'])|set(v3['plan']['new_evaluation_ids'])
        require(not baseline&blocked and not {old[c]['v3_group_id'] for c in baseline}&
                {old[c]['v3_group_id'] for c in blocked},'historical group leakage')
        ranked=sorted(set(tr.values()),key=lambda g:de.digest([ad.TASK,ad.SEED,'scale',f['fold'],g]))
        half=set(ranked[:len(ranked)//2])
        sizes={'v3_baseline':sorted(baseline),'half_external_groups':sorted(baseline|{c for c,g in tr.items() if g in half}),
               'all_external_groups':sorted(baseline|set(tr))}
        folds.append({'fold':f['fold'],'original_v3_fold':f,'nested_fit_ids':sizes,'external_group_order':ranked,
                      'fit_group_counts':{k:len({old[c]['v3_group_id'] if c in old else tr[c] for c in ids})
                                          for k,ids in sizes.items()}})
    return {'external_rows':result,'screened_components':groups,'links':links,'cross_source_links':cross,
            'unassessable_old_cases':unassessable,'counts':dict(Counter(r['role'] for r in result)),
            'group_counts':{role:len({r['external_group_id'] for r in result if r['role']==role})
                            for role in ('external_train','external_evaluation','quarantined')},
            'folds':folds,'old_v3_counts':v3['plan']['counts'],'old_v3_evaluation_ids':v3['plan']['new_evaluation_ids'],
            'external_evaluation_ids':sorted(ev),
            'limitations':['Matrix signatures and quantile distances are screens, not graph isomorphism or independent customer proof.',
                           'Different-size, partial, geomasked or reordered near-overlaps may evade screening.',
                           'Cross-source matches quarantine entire external components; no old role changes.',
                           'Reserved content not read; known public reserved links quarantined. Public data not blind.',
                           'Derived header-fleet partial-coverage task; source and size effects confounded.']}

def inspect(source,inventory,profile,v1,v3_path):
    require(de.sha(inventory)==PIN_AUDIT and de.sha(v1)==PIN_V1 and de.sha(v3_path)==PIN_V3,'reviewed input hash mismatch')
    audit=de.read(inventory);v3=de.read(v3_path)
    require(v3['status']=='FROZEN_EXPLORATORY' and v3['dataset_version']==3 and
            de.digest({k:v for k,v in v3.items() if k!='manifest_sha256_self'})==v3['manifest_sha256_self'],'v3 integrity')
    require(inv.audit(source)==audit,'inventory replay differs')
    old=de.audit(profile,v1)
    require(len(old['rows'])==264 and de.digest(old)==v3['source']['source_audit_digest'],'historical source audit drift')
    entries=source_entries();rows=audit['rows'];screens={};transforms={}
    for r in rows:
        src=load_external(source,r,entries);cid=r['case_id'];screens[cid]=matrix_screen(src['matrix'])
        if r['status']=='PARSED_REVIEW_REQUIRED':
            p=ad.adapt(src,cid);ds,cs=ad.quantities(src,p);g=ad.planar_graph_input(p)
            transforms[cid]={'adapter_sha256':de.digest(p),'scalar_features':sel.features(p,ds,cs),
                             'graph_nodes':len(g['x']),'graph_sha256':de.digest({k:v.tolist() for k,v in g.items()})}
    links={tuple(sorted(ids)) for groups in audit['duplicate_screens'].values() for ids in groups}
    matrix_links=[];ids=sorted(screens)
    for j,c in enumerate(ids):
        for d in ids[j+1:]:
            reason=screen_pair(screens[c],screens[d])
            if reason:links.add((c,d));matrix_links.append({'case_ids':[c,d],'reason':reason})
    cross=[];unassessable=[];dims={s['locations'] for s in screens.values()}
    compared=0;preserved=0
    for r in old['rows']:
        if r['fleet_schema_status']!='PRESERVED':
            unassessable.append({'case_id':r['case_id'],'stops':r['stops'],'status':r['fleet_schema_status']});continue
        p=eb.load_case(profile,r);preserved+=1
        if len(p['travel_seconds']) not in dims:continue
        s=matrix_screen(p['travel_seconds'])
        for c,t in screens.items():
            if t['locations']!=s['locations']:continue
            compared+=1;reason=screen_pair(t,s)
            if reason:cross.append({'external_id':c,'old_id':r['case_id'],'reason':reason})
    plan=plan_external(rows,[list(g) for g in sorted(links)],sorted(cross,key=lambda e:(e['external_id'],e['old_id'])),unassessable,v3)
    plan['transforms']=transforms;plan['matrix_links']=matrix_links
    return {'version':'0.8.5','stage':'A.2b_review','status':'REVIEW_REQUIRED_NOT_FROZEN','task':ad.TASK,
            'source':{'inventory_sha256':PIN_AUDIT,'v3_sha256':PIN_V3,'v1_sha256':PIN_V1,
                      'old_audit_digest':de.digest(old),'profile_id':profile.name,'revision':inv.REVISION,
                      'source_manifest_sha256':de.sha(inv.MANIFEST),
                      'module_sha256':{Path(m.__file__).name:de.sha(m.__file__) for m in (inv,de,eb,ad,sel,ad.enc,ad.fleet_schema,ad.fleet_or,ad.objective_eval)},
                      'review_implementation_sha256':de.sha(__file__)},
            'plan':plan,'protocol':{'seed':ad.SEED,'nominal_seconds':ad.SECONDS,'algorithm':ad.fleet_or.ALGORITHM,
                                   'near_threshold':NEAR_THRESHOLD},
            'old_preserved':preserved,'old_unassessable':len(unassessable),'cross_source_same_dimension_pairs':compared}
