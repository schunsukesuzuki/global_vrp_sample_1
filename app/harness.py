import os,json,hashlib,difflib,time,traceback,statistics
from pathlib import Path
from app.problem import load_cases,verify,construct,demo
from app.solver import solve
from app.providers import native,chat,parse_proposal,sandbox_candidate
from app.spatial import report

ROOT=Path(os.getenv('ARTIFACT_DIR','artifacts')); SOURCE=Path(__file__).resolve().parents[1]
SPEC='R1: every customer exactly once; R2: capacity; R3: customer time windows and depot return; R4: fleet limit; R5: minimize total travel seconds; R6: same end-to-end optimization budget; R7: frozen verifier, NA validation only for selection, EU held out until selection; R8: no claims of exact optimality for heuristic reference.'
def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)); tmp.replace(path)
def read(path): return json.loads(path.read_text())
def state(folder,**kwargs):
    path=folder/'status.json'; old=read(path) if path.exists() else {}; dump(path,old|kwargs)
def hash_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def config(run_id,mode,budget,steps,iterations,seed):
    return dict(run_id=run_id,mode=mode,budget=budget,steps=steps,iterations=iterations,seed=seed)
def exact_small(p):
    # exhaustive permutations and partitions, only <=7 customers. Independent verifier.
    import itertools
    n=len(p['nodes'])-1
    if n>7: return None
    best=None
    for perm in itertools.permutations(range(1,n+1)):
        for cuts in range(1<<(n-1)):
            routes=[[perm[0]]]
            for i,v in enumerate(perm[1:]):
                if cuts>>i&1: routes.append([])
                routes[-1].append(v)
            m=verify(p,routes)
            if m['feasible'] and (best is None or m['cost']<best['cost']): best=m|{'routes':routes,'kind':'exact enumeration'}
    return best

def geojson(p,routes):
    return {'type':'FeatureCollection','features':[{'type':'Feature','properties':{'route':i,'schematic':True},'geometry':{'type':'LineString','coordinates':[[p['nodes'][j]['lon'],p['nodes'][j]['lat']] for j in [0]+r+[0]]}} for i,r in enumerate(routes) if r]}

def evaluate(p,method,cfg,code=None):
    start=time.perf_counter(); initial=None; info={}; candidates=[]
    if method=='greedy': candidates=[construct(p,seed=cfg['seed']+i) for i in range(8)]
    elif method=='earli':
        out=native('/predict',dict(run_id=cfg['run_id'],problem=p,count=8,seed=cfg['seed'])); candidates=out['candidates']; info={'backend':out['backend']}
    elif method=='agent':
        candidates,info=sandbox_candidate(code,p,cfg['seed'])
        if not isinstance(candidates,list) or len(candidates)>32: raise ValueError('candidate list contract')
    if method!='or':
        feasible=[(v['cost'],r) for r in candidates if (v:=verify(p,r))['feasible']]
        info['candidate_count']=len(candidates); info['valid_count']=len(feasible)
        if not feasible: raise ValueError('no valid warm start')
        initial=min(feasible,key=lambda x:x[0])[1]; info['warm_start_cost']=min(feasible,key=lambda x:x[0])[0]
    gen_time=time.perf_counter()-start
    # No hidden time allowance: over-budget candidate is rejected, but keep its raw initial output.
    if gen_time>=cfg['budget']:
        return dict(feasible=bool(initial),cost=verify(p,initial)['cost'] if initial else None,routes=initial or [],errors=['generation exceeded wall budget'],elapsed=gen_time,budget_pass=False,info=info,candidates=candidates)
    m=solve(p,cfg['budget']-gen_time,cfg['seed'],initial); m['elapsed']=time.perf_counter()-start; m['budget_pass']=m['elapsed']<=cfg['budget']+max(.15,.05*cfg['budget']); m['info']=info; m['candidates']=candidates
    return m

def run(cfg):
    folder=ROOT/cfg['run_id']; folder.mkdir(parents=True,exist_ok=True); state(folder,phase='initializing',done=False,config=cfg,history=[])
    try:
        (folder/'requirements.md').write_text(SPEC); dump(folder/'config.json',cfg)
        na=load_cases(os.getenv('DATA_DIR','data'),'NA',[20,21,22]); eu=load_cases(os.getenv('DATA_DIR','data'),'EU',[30,31,32]); na=na[:4]+[demo('NA',99,5)]; eu=eu[:5]
        if len({p['id'] for p in na+eu})!=len(na+eu): raise ValueError('duplicate dataset IDs')
        if cfg['mode']=='agent' and (os.getenv('ALLOW_PUBLIC_E2B')!='1' or not os.getenv('E2B_API_KEY')): raise RuntimeError('Agent requires ALLOW_PUBLIC_E2B=1 and E2B_API_KEY')
        dump(folder/'dataset_manifest.json',{'validation':[{'id':p['id'],'sha256':hash_obj(p),'source':p['source']} for p in na],'holdout':[{'id':p['id'],'sha256':hash_obj(p),'source':p['source']} for p in eu]})
        # Frozen inputs and evaluator for reproducibility; holdout never sent to proposal model.
        dump(folder/'validation_inputs.json',na); dump(folder/'holdout_inputs.json',eu)
        for name in ['problem.py','solver.py','harness.py','providers.py','spatial.py']:
            (folder/('frozen_'+name)).write_text((SOURCE/'app'/name).read_text())
        (folder/'frozen_policy.py').write_text((SOURCE/'worker/policy.py').read_text())
        refs={}
        for p in na+eu:
            state(folder,phase='reference '+p['id']); r=exact_small(p)
            if r is None: r=solve(p,max(2,cfg['budget']*2),cfg['seed'])|{'kind':'longer-budget heuristic reference'}
            refs[p['id']]=r
        dump(folder/'references.json',refs)
        if cfg['mode'] in ('metal','agent'):
            state(folder,phase='training JAX policy'); training=native('/train',dict(run_id=cfg['run_id'],steps=cfg['steps'],seed=cfg['seed'])); dump(folder/'training.json',training)
        methods=[('or','PyVRP ILS'),('greedy','Greedy multi-start + PyVRP')]
        if cfg['mode']!='demo': methods.append(('earli','EARLI-inspired Graph Transformer RL + PyVRP'))
        if cfg['mode']=='agent': methods += [('agent',None)]*cfg['iterations']
        history=[]; best=None; previous=''; best_code=None; best_method=None
        for idx,(method,name) in enumerate(methods):
            idir=folder/f'iteration_{idx:03}'; idir.mkdir(); state(folder,phase=f'iteration {idx}: {method}',history=history)
            code=None; reason='fixed comparison'; proposal=None
            try:
                if method=='agent':
                    prompt=f'''Return ONLY JSON with name, reason, code. Write Python standard-library function generate(problem, seed) returning list of candidate solutions (each list of routes of 1-based customer indices, depot omitted). At most 32 candidates. Contract: {SPEC}. problem schema: nodes [{'{lon,lat,demand,early,late,service}'}], matrix seconds, vehicles, capacity, horizon. No external access. Improve initialization algorithm, never evaluator. Prior NA validation summaries: {json.dumps(history)[-10000:]}. Previous candidate source: {previous[-8000:]}'''
                    proposal=chat(prompt); dump(idir/'proposal_raw.json',proposal); obj=parse_proposal(proposal['text']); code=obj['code']; name=obj['name']; reason=obj['reason']
                else:
                    code=(SOURCE/('worker/policy.py' if method=='earli' else 'app/problem.py' if method=='greedy' else 'app/solver.py')).read_text()
                (idir/'algorithm.py').write_text(code); (idir/'algorithm.diff').write_text(''.join(difflib.unified_diff(previous.splitlines(True),code.splitlines(True),fromfile='previous',tofile='current'))); previous=code
                dump(idir/'manifest.json',dict(algorithm=name,method=method,reason=reason,seed=cfg['seed'],code_sha256=hashlib.sha256(code.encode()).hexdigest(),spec_sha256=hash_obj(SPEC)))
                results=[]
                for p in na:
                    state(folder,phase=f'iteration {idx}: {p["id"]}'); m=evaluate(p,method,cfg,code); ref=refs[p['id']]; m['reference_kind']=ref['kind']; m['gap_pct']=100*(m['cost']-ref['cost'])/ref['cost'] if m['cost'] is not None and ref['cost'] else None; m['id']=p['id']; results.append(m); dump(idir/'results.json',results)
                    dump(idir/f'case_{len(results)-1}_geo.json',geojson(p,m['routes']))
                dump(idir/'results.json',results)
                gate=all(m['feasible'] and m['budget_pass'] for m in results); score=statistics.mean(m['cost'] for m in results) if gate else None
                accepted=gate and (best is None or score<best)
                if accepted: best=score; best_method=method; best_code=code; best_idx=idx
                row=dict(iteration=idx,algorithm=name,method=method,score=score,gate=gate,accepted=accepted,reason='all constraints and budget pass; lower mean travel' if accepted else 'no strict improvement or gate failed',cases=[{k:m[k] for k in ('id','cost','elapsed','feasible','budget_pass','gap_pct')} for m in results]); dump(idir/'decision.json',row)
                dump(idir/'requirement_checks.json',{'R1-R4':all(m['feasible'] for m in results),'R5':{'mean_travel_seconds':score,'reference_gaps':[m['gap_pct'] for m in results]},'R6':all(m['budget_pass'] for m in results),'R7':'fixed verifier and NA-only selection','R8':'reference kinds preserved'})
                if cfg['mode']=='agent':
                    try:
                        review=chat(f'Review algorithm change and requirement alignment R1-R8. Do not override deterministic gates. Cite evidence, identify uncertainty. {SPEC}\n{row}\nDiff:\n'+(idir/'algorithm.diff').read_text()[:14000]); dump(idir/'review.json',review)
                    except Exception as e: dump(idir/'review.json',{'error':str(e)})
            except Exception as e:
                row=dict(iteration=idx,algorithm=name or 'invalid proposal',method=method,score=None,gate=False,accepted=False,reason=str(e)); dump(idir/'decision.json',row)
            history.append(row); state(folder,history=history)
        if best_method is None: raise RuntimeError('No candidate passed all gates')
        state(folder,phase='EU holdout (no feedback to proposal model)')
        final=[]
        for p in eu:
            b=evaluate(p,'or',cfg); m=evaluate(p,best_method,cfg,best_code); ref=refs[p['id']]
            # Keep raw results, do not use EU to choose another candidate.
            final.append(dict(problem=p,baseline=b,selected=m,reference_kind=ref['kind'],reference_cost=ref['cost']))
        dump(folder/'holdout_results.json',final)
        for i,item in enumerate(final):
            dump(folder/f'eu_{i}_routes.geojson',geojson(item['problem'],item['selected']['routes']))
        for i,item in enumerate(final):
            p=item['problem']; m=item['selected']; spatial=report(p,m['routes'],folder/f'eu_{i}.png'); dump(folder/f'eu_{i}_spatial.json',spatial)
            if cfg['mode']=='agent':
                try: dump(folder/f'eu_{i}_vlm.json',chat(f'Explain route layout against R1-R8, do not infer road geometry or causal claims. Verified metrics { {k:m.get(k) for k in ("cost","feasible","errors","elapsed","budget_pass")} }. Spatial descriptors {spatial}.',folder/f'eu_{i}.png'))
                except Exception as e: dump(folder/f'eu_{i}_vlm.json',{'error':str(e)})
        recommendations=[]
        if any(not r['gate'] for r in history): recommendations.append('Regression gate + immutable artifact rollback; investigate rejected iterations.')
        if any(not i['selected']['budget_pass'] for i in final): recommendations.append('Latency SLO, queue tracing, CPU/OR fallback; monitor native GPU contention.')
        if any(not i['selected']['feasible'] for i in final): recommendations.append('Hard constraint alert; quarantine infeasible solutions, do not dispatch.')
        if any(i['baseline']['cost'] and i['selected']['cost'] and i['selected']['cost']>i['baseline']['cost'] for i in final): recommendations.append('Regional champion/challenger + drift checks; EU degradation observed.')
        if not recommendations: recommendations.append('Maintain feasibility and latency telemetry; no failure-based evidence for more complex AIOps yet.')
        dump(folder/'aiops.json',recommendations)
        state(folder,phase='complete',done=True,history=history,winner=best_idx,holdout=final,aiops=recommendations,validation=na)
    except Exception as e: state(folder,phase='failed',done=True,error=str(e)); (folder/'traceback.txt').write_text(traceback.format_exc())
