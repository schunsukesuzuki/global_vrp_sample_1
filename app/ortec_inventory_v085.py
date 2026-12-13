"""v0.8.5 Stage A.2a: pinned ORTEC inventory and semantic preflight, no solver inputs."""
import argparse
import hashlib
import re
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from app import dataset_expansion as de, expanded_benchmark as eb

VERSION='0.8.5'
REVISION='77a1a24e6b30baf3aab8931c020302c3975ca77e'
MANIFEST=Path(__file__).with_name('ortec_source_v085.json')
require=de.require
NAME=re.compile(r'ORTEC-VRPTW-ASYM-([0-9a-f]{8})-d([0-9]+)-n([0-9]+)-k([0-9]+)')
HEADERS={'NAME','COMMENT','TYPE','DIMENSION','EDGE_WEIGHT_TYPE','VEHICLES','EDGE_WEIGHT_FORMAT','CAPACITY'}
SECTIONS=('EDGE_WEIGHT_SECTION','NODE_COORD_SECTION','DEMAND_SECTION','DEPOT_SECTION','SERVICE_TIME_SECTION','TIME_WINDOW_SECTION')

def blob_hash(data):
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()

def identity(name):
    m=NAME.fullmatch(name)
    require(m is not None,'unexpected ORTEC name: '+name)
    return m.group(1),int(m.group(2)),int(m.group(3)),int(m.group(4))

def read_instance(data,stem):
    headers={};sections={};current=None;ended=False
    for raw in data.decode('utf-8').splitlines():
        s=raw.strip()
        if not s:continue
        require(not ended,'trailing content after EOF')
        if s=='EOF':ended=True;continue
        if s in SECTIONS:
            require(s not in sections,'duplicate section')
            current=s;sections[s]=[];continue
        if current is None:
            k,sep,v=s.partition(':');k=k.strip();v=v.strip()
            require(sep and k in HEADERS and k not in headers and v,'unknown/duplicate header: '+s)
            headers[k]=v
        else:
            # Strict integer source contract; no rounding or inferred missing values.
            require(all(re.fullmatch(r'[+-]?\d+',x) for x in s.split()),'noninteger/unknown section content: '+current)
            sections[current].append([int(x) for x in s.split()])
    require(ended and set(headers)==HEADERS and set(sections)==set(SECTIONS),'incomplete source contract')
    require(headers['NAME']==stem and headers['TYPE']=='VRPTW' and headers['COMMENT']=='ORTEC','source identity/type mismatch')
    require(headers['EDGE_WEIGHT_TYPE']=='EXPLICIT' and headers['EDGE_WEIGHT_FORMAT']=='FULL_MATRIX','explicit directed matrix required')
    group,day,customers,k=identity(stem);n=int(headers['DIMENSION']);cap=int(headers['CAPACITY']);fleet=int(headers['VEHICLES'])
    require(n==customers+1 and customers>0 and cap>0 and fleet==k and fleet>0,'header/name count mismatch')
    def nodes(key,width):
        rows=sections[key]
        require(len(rows)==n and all(len(r)==width+1 and r[0]==i+1 for i,r in enumerate(rows)),key+' index/shape mismatch')
        return np.asarray([r[1:] for r in rows],dtype=np.int64)
    coords=nodes('NODE_COORD_SECTION',2);dem=nodes('DEMAND_SECTION',1)[:,0]
    svc=nodes('SERVICE_TIME_SECTION',1)[:,0];tw=nodes('TIME_WINDOW_SECTION',2)
    require(sections['DEPOT_SECTION']==[[1],[-1]],'single depot 1 expected')
    m=sections['EDGE_WEIGHT_SECTION']
    require(len(m)==n and all(len(r)==n for r in m),'matrix dimensions')
    m=np.asarray(m,dtype=np.int64)
    require(np.all(m>=0) and np.all(np.diag(m)==0),'matrix domain/diagonal')
    require(dem[0]==0 and svc[0]==0 and np.all(dem[1:]>0) and np.all(svc>=0),'demand/service domain')
    require(np.all(tw>=0) and np.all(tw[:,0]<=tw[:,1]),'time window domain')
    return {'source_group':group,'day':day,'customers':customers,'vehicles_header':fleet,'capacity':cap,
            'coords':coords,'demand':dem,'service':svc,'windows':tw,'matrix':m}

def describe(p):
    m=p['matrix'];c=p['coords'];d=p['demand'];s=p['service'];tw=p['windows'];n=len(m)
    # Hashes retain source index order; sorted node tuples give an additional
    # permutation-insensitive screen, not a proof of cross-source uniqueness.
    nodes=np.column_stack([c,d,s,tw])
    structure=de.digest([p['capacity'],p['vehicles_header'],nodes.tolist()])
    semantic=de.digest([structure,m.tolist()])
    coarse=de.digest([p['capacity'],nodes[0].tolist(),sorted(map(tuple,nodes[1:].tolist()))])
    travel_sum=int(m.sum())
    # Ordered pair values; integer-safe for the reviewed source scale.
    asym=int(np.abs(m-m.T).sum())
    earliest=tw[0,0]+m[0,1:]
    begin=np.maximum(earliest,tw[1:,0])
    single_bad=(begin>tw[1:,1])|(begin+s[1:]+m[1:,0]>tw[0,1])|(d[1:]>p['capacity'])
    return {'source_group':p['source_group'],'day':p['day'],'customers':p['customers'],
            'vehicles_header':p['vehicles_header'],'capacity':p['capacity'],'total_demand':int(d.sum()),
            'capacity_lower_bound':int((int(d.sum())+p['capacity']-1)//p['capacity']),
            'header_capacity_ratio':float(d.sum()/(p['capacity']*p['vehicles_header'])),
            'depot_window':tw[0].tolist(),'total_service_seconds':int(s.sum()),
            'coord_bounds':[c.min(0).tolist(),c.max(0).tolist()],
            'coords_within_lat_lon_bounds':bool(np.all(np.abs(c[:,0])<=90) and np.all(np.abs(c[:,1])<=180)),
            'unique_coordinate_pairs':len({tuple(x) for x in c.tolist()}),
            'matrix_entries':n*n,'asymmetric':bool(asym),'directed_asymmetry':asym/(2*travel_sum) if travel_sum else 0.,
            'single_customer_infeasible_count':int(single_bad.sum()),
            'structure_sha256':structure,'semantic_sha256':semantic,'sorted_node_screen_sha256':coarse}

def groups(rows,key):
    g=defaultdict(list)
    for r in rows:
        if r.get(key) is not None:g[r[key]].append(r['case_id'])
    return [sorted(v) for v in g.values() if len(v)>1]

def checked_bytes(root,entry):
    p=root/entry['path']
    require(p.is_file() and not p.is_symlink(),'missing/invalid source: '+entry['path'])
    require(p.resolve().is_relative_to(root.resolve()),'source escapes root')
    data=p.read_bytes()
    require(len(data)==entry['bytes'] and blob_hash(data)==entry['git_blob_sha1'],'pinned blob mismatch: '+entry['path'])
    return data

def audit(root):
    root=Path(root);manifest=de.read(MANIFEST)
    require(manifest['revision']==REVISION and manifest['license']=='CC-BY-NC-4.0','source manifest mismatch')
    entries=manifest['entries'];public=[e for e in entries if e['role']=='public_candidate']
    reserved=[e for e in entries if e['role'].startswith('reserved_')]
    require(len(public)==250 and Counter(e['role'] for e in reserved)=={'reserved_final':100,'reserved_qualification':10,'reserved_test':1},'pinned inventory mismatch')
    lic=[e for e in entries if e['role']=='license'];require(len(lic)==1,'missing license pin')
    license_bytes=checked_bytes(root,lic[0])
    require(b'Attribution-NonCommercial 4.0' in license_bytes,'license content mismatch')
    require({p.name for p in (root/'instances').glob('*.txt')}=={Path(e['path']).name for e in public},'public inventory differs')
    # Reserve metadata only: never read reserved route instance data, configs or solutions.
    reserved_ids={identity(Path(e['path']).stem)[0] for e in reserved}
    reserved_blobs={e['git_blob_sha1'] for e in reserved}
    rows=[]
    for i,e in enumerate(public,1):
        stem=Path(e['path']).stem
        r={'case_id':'ortec:'+stem,'path':e['path'],'git_blob_sha1':e['git_blob_sha1'],'bytes':e['bytes']}
        data=checked_bytes(root,e) # hash drift aborts the entire audit
        r['raw_sha256']=hashlib.sha256(data).hexdigest()
        try:
            p=read_instance(data,stem);r.update(describe(p))
            r['reserved_link']=p['source_group'] in reserved_ids or e['git_blob_sha1'] in reserved_blobs
            r['status']='RESERVED_LINK' if r['reserved_link'] else 'PARSED_REVIEW_REQUIRED'
        except (ValueError,OverflowError) as err:
            r.update(status='BLOCKED',reason=str(err))
        rows.append(r)
        print(i,'/',len(public),stem,r['status'],flush=True)
    good=[r for r in rows if r['status']!='BLOCKED']
    screens={k:groups(good,k) for k in ('source_group','raw_sha256','semantic_sha256','structure_sha256','sorted_node_screen_sha256')}
    return {'version':VERSION,'stage':'A.2a_external_inventory','status':'REVIEW_REQUIRED_NOT_FROZEN',
            'source':{'repository':manifest['source'],'revision':REVISION,'license':manifest['license'],
                      'manifest_sha256':de.sha(MANIFEST),'license_sha256':hashlib.sha256(license_bytes).hexdigest()},
            'counts':dict(Counter(r['status'] for r in rows)),'reserved_counts':dict(Counter(e['role'] for e in reserved)),
            'public_cases':len(rows),'parsed_cases':len(good),'parsed_customers':sum(r['customers'] for r in good),
            'parsed_matrix_entries':sum(r['matrix_entries'] for r in good),
            'asymmetric_cases':sum(r['asymmetric'] for r in good),
            'coordinate_bound_compatible_cases':sum(r['coords_within_lat_lon_bounds'] for r in good),
            'single_customer_infeasible_cases':sum(r['single_customer_infeasible_count']>0 for r in good),
            'header_capacity_shortfall_cases':sum(r['capacity_lower_bound']>r['vehicles_header'] for r in good),
            'duplicate_screens':screens,'rows':rows,
            'limitations':['Inventory audit only; no eligible training cohort, source conversion, OR solver run or teacher observations.',
                           'Anonymized planar coordinate values must not be relabeled as geographic degrees.',
                           'VEHICLES header is not necessarily a hard competition fleet cap; official validator does not check route count.',
                           'No objective mapping yet: original requires all customers and minimizes driving duration; current solver allows partial coverage.',
                           'Reserved names/blob hashes screened without reading reserved contents; cross-source and near/permuted duplicates still require review.',
                           'Public availability does not establish blind evaluation or independent customers; noncommercial research license only.']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(not a.output.exists() and not a.output.resolve().is_relative_to(a.source.resolve()),'exclusive output outside source required')
    report=audit(a.source)
    a.output.parent.mkdir(parents=True,exist_ok=True);eb.write_new(a.output,report)
    print('Inventory audit written:',a.output,'SHA256:',de.sha(a.output),flush=True)
    print('Counts:',report['counts'],'parsed customers:',report['parsed_customers'],'reserved:',report['reserved_counts'],flush=True)
    print('REVIEW_REQUIRED_NOT_FROZEN: no cases admitted to training',flush=True)
if __name__=='__main__':main()
