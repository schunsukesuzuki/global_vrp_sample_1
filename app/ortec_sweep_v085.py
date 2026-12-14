"""A.2c: planar feature injection into the immutable historical search kernel.
No global monkeypatch, no checkpoint training, no coordinate relabeling.
"""
import math
from pathlib import Path
from types import FunctionType
from collections import Counter
import numpy as np
from app import neural_features as nf, neural_search as ns, portfolio as pf
from app import objective_eval as ev, dataset_expansion as de, expanded_benchmark as eb
from app import ortec_adapter_v085 as ad, ortec_review_v085 as rev, ortec_inventory_v085 as inv
from app import algorithm_selector as sel, ortec_dataset_v085 as freeze_cli, fleet_verify

CAP=1000000
SEED=42
TOPK=4
SMOKE_CAP=4096
PIN_V4='3d10871a571bbeb3926a1749dd6844e07e4d2e8255eb40ab2015e030b8873dca'
PIN_SELF='d6c9522dfc7268a0e8323da9b8af35ab42fac8fd4af0dd13f9fe792f41f8e98c'
PIN_REVIEW='7a22b2bc74b0ff0bfffe01a53c5a8def7a2b219adaa17ebed3a70fc4340bf475'
PIN_PROPOSAL='7f84284a6b533877dcca8005818d692996e676098c87dd846d5d78faf2c101f0'
PIN_NS='36eda60c55be724cff478a9da8ebf8eae0bcc772704724c025cee54c35852315'
PIN_NF='ca85920941e3b62e0b4cf43dcb06453e744491d51712f27658c3e326976abe9c'
PROTOCOL='v085-ortec-planar-frozen-rankers-v1'
require=de.require

class PlanarFeatures(nf.Features):
    """Reuse all historical feature methods. Only the initializer reads x/y.
    Same case-local standardization, 0.01 scale floor in source units and clipping.
    No geographic interpretation; learned ranker is transferred out of domain.
    """
    def __init__(self,p,ds,cs):
        require(p['schema_version']==ad.TASK and p['coordinate_system']=='ortec_planar_unlocated','planar task required')
        self.p=p;self.ds=ds;self.cs=cs;self.v=p['visits'];self.k=p['fleet'];self.m=p['travel_seconds']
        self.loc=[v['location'] for v in self.v];self.n=len(self.v);self.K=len(self.k)
        require(all(set(x)=={'x','y'} for x in p['locations']),'planar coordinates required')
        xy=np.asarray([[x['x'],x['y']] for x in p['locations']],dtype=np.float64)
        self.xy=np.clip((xy-xy.mean(axis=0))/np.maximum(xy.std(axis=0),.01),-8,8)
        require(np.isfinite(self.xy).all(),'nonfinite planar features')
        self.vrows={};self.neighbors={};self.graphrows={}
        self.krows=np.asarray([self.vehicle(k) for k in range(self.K)],np.float32)

def planar_solver():
    require(de.sha(ns.__file__)==PIN_NS and de.sha(nf.__file__)==PIN_NF,'historical feature/search source drift')
    # Bind only Features in a private globals dictionary; historical module is unchanged.
    g=dict(ns.solve.__globals__);g['Features']=PlanarFeatures
    return FunctionType(ns.solve.__code__,g,ns.solve.__name__,ns.solve.__defaults__,ns.solve.__closure__)

def frozen(path):
    require(de.sha(path)==PIN_V4,'v4 file hash mismatch')
    m=de.read(path)
    require(m['dataset_version']==4 and m['status']=='FROZEN_EXPLORATORY' and m['task']==ad.TASK and
            m['manifest_sha256_self']==PIN_SELF==de.digest({k:v for k,v in m.items() if k!='manifest_sha256_self'}),'v4 manifest mismatch')
    require(m['review_sha256']==PIN_REVIEW and m['proposal_sha256']==PIN_PROPOSAL and
            m['base_v3_sha256']==rev.PIN_V3 and all(m['review'][k].strip() for k in ('reviewer','rationale')),'v4 review mismatch')
    plan=m['plan'];allrows=plan['external_rows']
    require(len(allrows)==len({r['case_id'] for r in allrows})==250 and
            Counter(r['role'] for r in allrows)=={'external_train':199,'external_evaluation':49,'quarantined':1,'semantic_alias':1},'v4 role inventory')
    rows=sorted((r for r in allrows if r['role'] in ('external_train','external_evaluation')),key=lambda r:r['case_id'])
    tr={r['external_group_id'] for r in rows if r['role']=='external_train'}
    evg={r['external_group_id'] for r in rows if r['role']=='external_evaluation'}
    require(len(tr)==194 and len(evg)==48 and not tr&evg,'v4 group inventory')
    e=m['verification_evidence']
    require(len(e)==248 and {r['case_id'] for r in e}=={r['case_id'] for r in rows} and
            all(r['status']=='VERIFIED' and r['nonempty'] for r in e),'v4 qualification mismatch')
    modules=(inv,de,eb,ad,sel,ad.enc,ad.fleet_schema,ad.fleet_or,ad.objective_eval)
    s=m['source']
    require(s['module_sha256']=={Path(x.__file__).name:de.sha(x.__file__) for x in modules}
            and s['review_implementation_sha256']==de.sha(rev.__file__)
            and s['qualification_implementation_sha256']==de.sha(freeze_cli.__file__)
            and s['fleet_verify_sha256']==de.sha(fleet_verify.__file__)
            and s['source_manifest_sha256']==de.sha(inv.MANIFEST),'frozen adapter source drift')
    return m,rows

def load_case(source,row,m,entries):
    src=rev.load_external(source,row,entries);p=ad.adapt(src,row['case_id']);ds,cs=ad.quantities(src,p)
    t=m['plan']['transforms'][row['case_id']]
    require(de.digest(p)==t['adapter_sha256'],'adapter drift')
    x=sel.features(p,ds,cs)
    require(set(x)==set(t['scalar_features']) and all(math.isclose(x[k],t['scalar_features'][k],rel_tol=1e-12,abs_tol=1e-12) for k in x),'scalar drift')
    return src,p,ds,cs,x

def smoke_rows(rows):
    train=sorted((r for r in rows if r['role']=='external_train'),key=lambda r:(r['customers'],r['case_id']))
    require(len(train)>=3,'smoke train inventory')
    return [train[0],train[len(train)//2],train[-1]]

METRICS=('served_count','unserved_count','used_vehicle_count','total_travel_seconds','all_served')
def checked_measurement(src,p,sol,arm,limit,verify_trace):
    sc=ev.score(p,sol);v=ad.source_replay(src,sol,p['case_id'])
    require(sc['priority']==['unserved_count','total_travel_seconds'] and
            all(sc['verification'][k]==v[k] for k in METRICS),'source/adapter replay disagreement')
    meta=sol['meta'];verify_trace(sol,sc)
    require(meta['arm']==arm and meta['seed']==SEED and meta['topk']==TOPK and
            meta['budget_mode']=='evaluations' and meta['budget_limit']==limit,'search protocol mismatch')
    count=meta['evaluations'];seconds=meta['algorithm_seconds'];reason=meta['stop_reason']
    require(type(count) is int and 0<=count<=limit and math.isfinite(seconds) and seconds>=0 and
            reason in ('search_exhausted','evaluation_limit'),'invalid search budget or safety timeout')
    require(reason!='evaluation_limit' or count==limit,'evaluation stop count')
    require(meta['objective_vector']==sc['vector'],'incumbent objective mismatch')
    require(all(type(x['evaluations']) is int and 0<=x['evaluations']<=count and
                math.isfinite(x['elapsed_seconds']) and 0<=x['elapsed_seconds']<=seconds
                for x in meta['incumbent_trace']),'trace counters outside budget')
    met={k:v[k] for k in METRICS}|{'objective_vector':sc['vector'],'algorithm_seconds':seconds,
         'evaluations':count,'stop_reason':reason}
    return met,sc

def search_level(src,p,ds,cs,directory,limit,offset,predict,imitation,verify_trace):
    directory.mkdir(parents=True,exist_ok=False)
    solve=planar_solver();out={};hashes={}
    order=pf.ARMS[offset%4:]+pf.ARMS[:offset%4]
    for name in order:
        arm='neural_topk' if name=='imitation_topk' else name
        sol=solve(p,ds,cs,arm,'evaluations',limit,SEED,TOPK,
                  imitation if name=='imitation_topk' else predict if name=='neural_topk' else None)
        if name=='imitation_topk':
            sol['meta']['arm']=name;sol['solver']+='-imitation'
        met,sc=checked_measurement(src,p,sol,name,limit,verify_trace)
        for suffix,data in (('_solution.json',sol),('_verification.json',sc)):
            path=directory/(name+suffix);eb.write_new(path,data);hashes[path.name]=de.sha(path)
        out[name]=met
    # Same historical observed-portfolio tie break; timing not part of arm labels.
    _,rec=(None,pf.recommend(p,directory,out,{a:limit for a in pf.ARMS},directory))
    require(rec['status']=='VERIFIED','portfolio verification failed')
    for name in ('recommendation.json','recommended_solution.json','recommended_verification.json'):
        hashes[name]=de.sha(directory/name)
    return out,hashes

def validate_case(directory,row,record,src,p,x,verify_trace,levels=None):
    levels={str(u):CAP*u//4 for u in sel.LEVELS} if levels is None else levels
    require(record['case_id']==row['case_id'] and record['status']=='VERIFIED' and
            record['split']==record['v4_role']==row['role'] and record['group_id']==row['external_group_id'] and
            record['task']==ad.TASK and record['raw_type']=='cvrptw' and
            record['stops']==row['customers'] and record['vehicles']==row['vehicles_header'] and
            record['raw_sha256']==row['raw_sha256'] and record['artifact_sha256']==de.digest(p),'case identity mismatch')
    require(set(record['features'])==set(x) and all(math.isclose(x[k],record['features'][k],rel_tol=1e-12,abs_tol=1e-12) for k in x),'feature mismatch')
    require(set(record['measurements'])==set(record['evidence_sha256'])==set(levels),'level inventory')
    for u,limit in levels.items():
        d=Path(directory)/('budget_'+u);met=record['measurements'][u];hs=record['evidence_sha256'][u]
        expected={a+s for a in pf.ARMS for s in ('_solution.json','_verification.json')}|{'recommendation.json','recommended_solution.json','recommended_verification.json'}
        require(set(met)==set(pf.ARMS) and set(hs)==expected and {f.name for f in d.iterdir()}==expected,'arm evidence inventory')
        require(all(de.sha(d/name)==h for name,h in hs.items()),'arm file hash drift')
        for arm in pf.ARMS:
            sol=de.read(d/(arm+'_solution.json'));actual,sc=checked_measurement(src,p,sol,arm,limit,verify_trace)
            require(actual==met[arm] and sc==de.read(d/(arm+'_verification.json')),'measurement replay mismatch')
        best=min(pf.ARMS,key=lambda a:(met[a]['objective_vector'],pf.ARMS.index(a)))
        rec=de.read(d/'recommendation.json')
        require(rec['status']=='VERIFIED' and rec['selected_arm']==best and rec['objective_vector']==met[best]['objective_vector']
                and de.read(d/'recommended_solution.json')==de.read(d/(best+'_solution.json'))
                and de.read(d/'recommended_verification.json')==de.read(d/(best+'_verification.json')),'portfolio evidence mismatch')
    return record
