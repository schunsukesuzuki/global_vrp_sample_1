import os,json,hashlib,difflib,time,traceback,statistics
from pathlib import Path
from app.problem import load_real_splits,verify,construct
from app.solver import solve
from app.providers import native,chat,parse_proposal,sandbox_candidate
from app.spatial import report
from app import journal
from app.preflight import audit_dataset

ROOT=Path(os.getenv('ARTIFACT_DIR','artifacts')); SOURCE=Path(__file__).resolve().parents[1]
SPEC='R1: every customer exactly once; R2: capacity; R3: customer time windows and depot return; R4: fleet limit; R5: minimize total travel seconds; R6: same end-to-end optimization budget; R7: frozen verifier, NA validation only for selection, EU held out until selection; R8: no claims of exact optimality for heuristic reference.'
def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)); tmp.replace(path)
def read(path): return json.loads(path.read_text())
def state(folder,**kwargs):
    path=folder/'status.json'; old=read(path) if path.exists() else {}; dump(path,old|kwargs)
def hash_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def config(run_id,mode,budget,steps,iterations,seed,hypothesis='',parent_run_id=None,ack_travel_only=False):
    return dict(run_id=run_id,mode=mode,budget=budget,steps=steps,iterations=iterations,seed=seed,app_version=journal.VERSION,hypothesis=hypothesis,parent_run_id=parent_run_id,ack_travel_only=ack_travel_only)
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
    from app.problem import route_coordinates
    features=[]
    for i,r in enumerate(routes):
        coords=route_coordinates(p,r)
        if len(coords)>=2: features.append({'type':'Feature','properties':{'route':i,'schematic':True},'geometry':{'type':'LineString','coordinates':coords}})
        elif coords: features.append({'type':'Feature','properties':{'route':i,'schematic':True},'geometry':{'type':'Point','coordinates':coords[0]}})
    return {'type':'FeatureCollection','features':features}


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
        info['candidate_count']=len(candidates); info['valid_count']=len(feasible); info['unique_valid_count']=len({tuple(sorted(tuple(r) for r in routes)) for _,routes in feasible})
        if not feasible: return dict(feasible=False,cost=None,routes=[],errors=['no valid warm start'],elapsed=time.perf_counter()-start,budget_pass=False,info=info,candidates=candidates,outcome='NO_VALID_WARM_START')
        initial=min(feasible,key=lambda x:x[0])[1]; info['warm_start_cost']=min(feasible,key=lambda x:x[0])[0]
    gen_time=time.perf_counter()-start
    # No hidden time allowance: over-budget candidate is rejected, but keep its raw initial output.
    if gen_time>=cfg['budget']:
        return dict(feasible=bool(initial),cost=verify(p,initial)['cost'] if initial else None,routes=initial or [],errors=['generation exceeded wall budget'],elapsed=gen_time,budget_pass=False,info=info,candidates=candidates,outcome='BUDGET_EXCEEDED')
    m=solve(p,cfg['budget']-gen_time,cfg['seed'],initial); m['elapsed']=time.perf_counter()-start; m['budget_pass']=m['elapsed']<=cfg['budget']+max(.15,.05*cfg['budget']); m['info']=info; m['candidates']=candidates
    m['outcome']='FEASIBLE' if m['feasible'] else 'NO_FEASIBLE_SOLUTION'
    return m

def run(cfg):
    folder=ROOT/cfg['run_id']; folder.mkdir(parents=True,exist_ok=True); state(folder,phase='initializing',done=False,config=cfg,history=[],data_kind='real_customer_derived')
    def log(kind,payload,idx=None):
        journal.append(ROOT,kind,payload,run_id=cfg['run_id'],iteration=idx)
    try:
        journal.initialize(ROOT)
        log('run_started',{'config':cfg,'source':journal.source_manifest(),'hypothesis':cfg.get('hypothesis') or 'No human hypothesis supplied; fixed comparisons or agent proposals will be recorded separately.','selection_protocol':'NA validation only; EU holdout not fed back to proposal model.'})
        (folder/'requirements.md').write_text(SPEC); dump(folder/'config.json',cfg)
        data_root=Path(os.getenv('DATA_DIR','data'))
        state(folder,phase='Gate 0: problem validity')
        log('preflight_started',{'requirements':SPEC,'ack_travel_only':cfg.get('ack_travel_only',False),'audit_only':cfg['mode']=='audit'})
        try: dataset=load_real_splits(data_root)
        except Exception as e:
            pre={'status':'BLOCKED','dataset_issues':[str(e)],'cases':[],'note':'Dataset could not be loaded; no optimization started.'}
            dump(folder/'preflight.json',pre); state(folder,preflight=pre)
            log('preflight_decision',pre)
            raise
        # Freeze normalized input even when optimization is blocked. No generated code may alter it.
        dump(folder/'gate0_inputs.json',dataset)
        if isinstance(dataset,dict) and isinstance(dataset.get('import_audit'),str):
            name=dataset['import_audit']
            if Path(name).name==name and name.startswith('import_audit_') and name.endswith('.jsonl'):
                source=data_root/'real'/name
                if source.is_file() and journal.sha(source)==dataset.get('import_audit_sha256'):
                    (folder/'import_audit.jsonl').write_bytes(source.read_bytes()); log('dataset_import_evidence',{'artifact':'import_audit.jsonl','sha256':journal.sha(folder/'import_audit.jsonl')})
                else: log('dataset_import_evidence',{'warning':'Import log missing or digest mismatch; consult source files.'})
        (folder/'frozen_preflight.py').write_text((SOURCE/'app/preflight.py').read_text())
        (folder/'frozen_import_routific.py').write_text((SOURCE/'scripts/import_routific.py').read_text())
        partial=[]
        def record_case(row):
            partial.append(row)
            dump(folder/'preflight.json',{'status':'RUNNING','cases':partial})
            log('preflight_case',row)
            state(folder,preflight={'status':'RUNNING','cases':partial})
        pre=audit_dataset(dataset,data_root/'real'/'raw',cfg.get('ack_travel_only',False),on_case=record_case)
        dump(folder/'preflight.json',pre); state(folder,preflight=pre)
        log('preflight_decision',pre|{'artifact':'preflight.json','normalized_input_sha256':journal.sha(folder/'gate0_inputs.json'),'next_direction':'Review source reconciliation, objective and feasibility proofs; create a new explicitly selected dataset. Never relax constraints automatically.' if pre['status']=='BLOCKED' else 'Proceed to solver evaluation; necessary conditions are not a feasibility guarantee.'})
        if pre['status']!='PASS_NECESSARY_CHECKS' or cfg['mode']=='audit':
            phase='preflight_blocked' if pre['status']=='BLOCKED' else 'preflight_complete'
            log('run_finished',{'phase':phase,'preflight_status':pre['status'],'optimization_started':False,'next_direction':'Review Gate 0 evidence before a new optimization run.','human_review':'pending'})
            state(folder,phase=phase,done=True,history=[],aiops=['Gate 0 audit only: no optimization measurements. Do not dispatch or infer solver failure.']); return
        train_cases=dataset['splits']['train']; na=dataset['splits']['validation']; eu=dataset['splits']['holdout']
        if len({p['id'] for p in na+eu})!=len(na+eu): raise ValueError('duplicate dataset IDs')
        if cfg['mode']=='agent' and (os.getenv('ALLOW_PUBLIC_E2B')!='1' or not os.getenv('E2B_API_KEY') or os.getenv('ALLOW_ROUTIFIC_E2B')!='1'): raise RuntimeError('Agent requires E2B_API_KEY, ALLOW_PUBLIC_E2B=1 and license-approved ALLOW_ROUTIFIC_E2B=1')
        dump(folder/'dataset_manifest.json', {k:v for k,v in dataset.items() if k!='splits'} | {k:[{'id':p['id'],'sha256':hash_obj(p),'source':p['source'],'provenance':p['provenance'],'stops':len(p['nodes'])-1} for p in cases] for k,cases in dataset['splits'].items()})
        log('protocol_frozen',{'spec_sha256':hash_obj(SPEC),'requirements':SPEC,'budget_seconds':cfg['budget'],'dataset_manifest_sha256':journal.sha(folder/'dataset_manifest.json'),'splits':{k:[{'id':p['id'],'sha256':hash_obj(p)} for p in cases] for k,cases in dataset['splits'].items()},'warning':'A previously inspected holdout is exploratory if reused; use fresh cases for confirmatory evaluation. Cross-run scores require the same cases, objective and budget.'})
        dump(folder/'training_inputs.json',train_cases)
        # Frozen inputs and evaluator for reproducibility; holdout never sent to proposal model.
        dump(folder/'validation_inputs.json',na); dump(folder/'holdout_inputs.json',eu)
        for name in ['problem.py','solver.py','harness.py','providers.py','spatial.py','journal.py']:
            (folder/('frozen_'+name)).write_text((SOURCE/'app'/name).read_text())
        (folder/'frozen_policy.py').write_text((SOURCE/'worker/policy.py').read_text())
        refs={}
        for p in na:
            state(folder,phase='reference '+p['id']); r=exact_small(p)
            if r is None: r=solve(p,max(2,cfg['budget']*2),cfg['seed'])|{'kind':'longer-budget heuristic reference'}
            refs[p['id']]=r
            dump(folder/'references.json',refs)
            log('reference_finished',{'case_id':p['id'],'cost':r.get('cost'),'feasible':r.get('feasible'),'kind':r['kind'],'errors':r.get('errors',[])})
        dump(folder/'references.json',refs)
        if cfg['mode'] in ('metal','agent'):
            state(folder,phase='training JAX policy')
            log('training_started',{'steps':cfg['steps'],'seed':cfg['seed'],'case_ids':[p['id'] for p in train_cases]})
            training=native('/train',dict(run_id=cfg['run_id'],steps=cfg['steps'],seed=cfg['seed'],cases=train_cases)); dump(folder/'training.json',training)
            log('training_finished',{'training':{k:v for k,v in training.items() if k!='checkpoint'},'checkpoint':'checkpoint/','artifact':'training.json','sha256':journal.sha(folder/'training.json')})
        methods=[('or','PyVRP ILS'),('greedy','Greedy multi-start + PyVRP')]
        if cfg['mode']!='demo': methods.append(('earli','EARLI-inspired Graph Transformer RL + PyVRP'))
        if cfg['mode']=='agent': methods += [('agent',None)]*cfg['iterations']
        history=[]; best=None; previous=''; best_code=None; best_method=None; best_idx=None; baseline_score=None; last_direction='establish baseline'; last_model_review=''
        for idx,(method,name) in enumerate(methods):
            idir=folder/f'iteration_{idx:03}'; idir.mkdir(); state(folder,phase=f'iteration {idx}: {method}',history=history)
            code=None; reason='fixed comparison'; proposal=None; results=[]; review=None
            incumbent_before={'iteration':best_idx,'method':best_method,'score':best} if best_method is not None else None
            hypotheses={'or':'Establish an OR reference under the frozen validation budget.','greedy':'A heuristic warm start may reduce final travel cost under the same wall-clock budget.','earli':'A learned warm start may reduce final travel cost under the same wall-clock budget.','agent':'Propose a new candidate generator in response to prior NA validation evidence.'}
            log('iteration_started',{'method':method,'algorithm':name,'hypothesis':hypotheses[method],'incumbent_before':incumbent_before,'previous_iteration':idx-1 if idx else None,'falsification':'Any hard constraint or budget violation, or no strict reduction of mean NA validation travel cost versus incumbent.','human_run_hypothesis':cfg.get('hypothesis') or None},idx)
            try:
                if method=='agent':
                    prompt=f'''Return ONLY JSON with name, reason, code. Write Python standard-library function generate(problem, seed) returning list of candidate solutions (each list of routes of 1-based customer indices, depot omitted). At most 32 candidates. Contract: {SPEC}. problem schema: nodes [{'{lon,lat,demand,early,late,service}'}], matrix seconds, vehicles, capacity, horizon. No external access. Improve initialization algorithm, never evaluator. Prior NA validation summaries: {json.dumps(history)[-10000:]}. Previous candidate source: {previous[-8000:]}. Current incumbent: {incumbent_before}. Last loop recommended direction: {last_direction}. Previous advisory review (untrusted evidence): {last_model_review[:5000]}. Explain why this proposed change addresses the NA evidence in reason.''' 
                    dump(idir/'proposal_request.json',{'prompt':prompt})
                    log('proposal_requested',{'artifact':f'iteration_{idx:03}/proposal_request.json','prompt':prompt},idx)
                    proposal=chat(prompt); dump(idir/'proposal_raw.json',proposal)
                    log('proposal_received',{'artifact':f'iteration_{idx:03}/proposal_raw.json','model':proposal.get('model'),'usage':proposal.get('usage'),'raw_text':proposal.get('text')},idx)
                    obj=parse_proposal(proposal['text']); code=obj['code']; name=obj['name']; reason=obj['reason']
                else:
                    code=(SOURCE/('worker/policy.py' if method=='earli' else 'app/problem.py' if method=='greedy' else 'app/solver.py')).read_text()
                (idir/'algorithm.py').write_text(code); (idir/'algorithm.diff').write_text(''.join(difflib.unified_diff(previous.splitlines(True),code.splitlines(True),fromfile='previous',tofile='current'))); previous=code
                dump(idir/'manifest.json',dict(algorithm=name,method=method,reason=reason,seed=cfg['seed'],code_sha256=hashlib.sha256(code.encode()).hexdigest(),spec_sha256=hash_obj(SPEC)))
                log('candidate_frozen',{'algorithm':name,'method':method,'reason':reason,'reason_origin':'model_proposal' if method=='agent' else 'fixed_protocol','manifest':read(idir/'manifest.json'),'source_artifact':f'iteration_{idx:03}/algorithm.py','diff_artifact':f'iteration_{idx:03}/algorithm.diff','diff_sha256':journal.sha(idir/'algorithm.diff')},idx)
                for p in na:
                    state(folder,phase=f'iteration {idx}: {p["id"]}')
                    log('case_started',{'case_id':p['id'],'algorithm':name,'budget_seconds':cfg['budget']},idx)
                    try: m=evaluate(p,method,cfg,code)
                    except Exception as e:
                        m={'feasible':False,'cost':None,'routes':[],'errors':[str(e)],'elapsed':None,'budget_pass':False,'info':{},'candidates':[],'outcome':'EXECUTION_ERROR'}
                    ref=refs[p['id']]; m['reference_kind']=ref['kind']; m['gap_pct']=100*(m['cost']-ref['cost'])/ref['cost'] if m['cost'] is not None and ref['cost'] else None; m['id']=p['id']; results.append(m); dump(idir/'results.json',results)
                    dump(idir/f'case_{len(results)-1}_geo.json',geojson(p,m['routes']))
                    log('case_finished',{'case_id':p['id'],'metrics':{k:m.get(k) for k in ('cost','feasible','budget_pass','elapsed','gap_pct','reference_kind','errors','info','outcome')},'results_artifact':f'iteration_{idx:03}/results.json'},idx)
                dump(idir/'results.json',results)
                gate=all(m['feasible'] and m['budget_pass'] for m in results); score=statistics.mean(m['cost'] for m in results) if gate else None
                accepted=gate and (best is None or score<best)
                if accepted: best=score; best_method=method; best_code=code; best_idx=idx
                if method=='or': baseline_score=score
                row=dict(iteration=idx,algorithm=name,method=method,score=score,gate=gate,accepted=accepted,reason='all constraints and budget pass; lower mean travel' if accepted else 'no strict improvement or gate failed',cases=[{k:m[k] for k in ('id','cost','elapsed','feasible','budget_pass','gap_pct')} | {'outcome':m.get('outcome')} for m in results]); dump(idir/'decision.json',row)
                dump(idir/'requirement_checks.json',{'R1-R4':all(m['feasible'] for m in results),'R5':{'mean_travel_seconds':score,'reference_gaps':[m['gap_pct'] for m in results]},'R6':all(m['budget_pass'] for m in results),'R7':'fixed verifier and NA-only selection','R8':'reference kinds preserved'})
                log('gate_decided',{'decision':row,'requirement_checks':read(idir/'requirement_checks.json')},idx)
                if cfg['mode']=='agent':
                    try:
                        review_prompt=f'Review algorithm change and requirement alignment R1-R8. Do not override deterministic gates. Cite evidence, identify uncertainty, and propose the next falsifiable hypothesis. {SPEC}\n{row}\nDiff:\n'+(idir/'algorithm.diff').read_text()[:14000]
                        dump(idir/'review_request.json',{'prompt':review_prompt}); log('review_requested',{'prompt':review_prompt},idx)
                        review=chat(review_prompt); dump(idir/'review.json',review); log('model_review',{'artifact':f'iteration_{idx:03}/review.json','review':review,'advisory_only':True},idx)
                    except Exception as e:
                        dump(idir/'review.json',{'error':str(e)}); log('review_failed',{'error':str(e)},idx)
            except Exception as e:
                row=dict(iteration=idx,algorithm=name or 'invalid proposal',method=method,score=None,gate=False,accepted=False,reason=str(e),cases=[]); dump(idir/'decision.json',row)
                log('iteration_error',{'error':str(e),'stage':'proposal or candidate evaluation','traceback':traceback.format_exc()},idx)
            row['outcome']='IMPROVED' if row['accepted'] and incumbent_before else 'BASELINE_ESTABLISHED' if row['accepted'] else 'FEASIBLE_NOT_IMPROVED' if row['gate'] else 'GATE_FAILED'
            dump(idir/'decision.json',row)
            direction=journal.next_direction(row,incumbent_before)
            last_direction=direction; last_model_review=(review or {}).get('text','') or ''
            record={'hypothesis':hypotheses[method],'proposal_reason':reason,'decision':row,'incumbent_before':incumbent_before,'incumbent_after':{'iteration':best_idx,'method':best_method,'score':best} if best_method is not None else None,'vs_incumbent':journal.comparable_delta(row['score'],incumbent_before['score'] if incumbent_before else None),'vs_or_baseline':journal.comparable_delta(row['score'],baseline_score),'comparison_scope':'same run only; same NA validation and budget','next_direction':direction,'next_direction_origin':'deterministic advisory rule, not model or human approval','human_review':'pending','evidence_dir':f'iteration_{idx:03}','artifacts':{f.name:journal.sha(f) for f in idir.iterdir() if f.is_file()}}
            dump(idir/'loop_summary.json',record)
            log('iteration_decision',record,idx)
            history.append(row); state(folder,history=history)
        if best_method is None: raise RuntimeError('No candidate passed all gates')
        state(folder,phase='EU holdout (no feedback to proposal model)')
        final=[]
        for p in eu:
            ref=exact_small(p)
            if ref is None: ref=solve(p,max(2,cfg['budget']*2),cfg['seed'])|{'kind':'longer-budget heuristic reference'}
            refs[p['id']]=ref
            b=evaluate(p,'or',cfg); m=b if best_method=='or' else evaluate(p,best_method,cfg,best_code)
            nn=None
            if cfg['mode']!='demo':
                try: nn=m if best_method=='earli' else evaluate(p,'earli',cfg)
                except Exception as e: nn={'error':str(e),'feasible':False,'routes':[]} 
            # Keep raw results, do not use EU to choose another candidate.
            final.append(dict(problem=p,baseline=b,selected=m,reference_kind=ref['kind'],reference_cost=ref['cost'],earli=nn))
            dump(folder/'holdout_results.json',final)
            log('holdout_case_finished',{'case_id':p['id'],'reference_kind':ref['kind'],'reference_cost':ref['cost'],'results':{k:{f:v.get(f) for f in ('cost','feasible','budget_pass','elapsed','errors','error','outcome')} for k,v in [('baseline',b),('selected',m),('earli',nn)] if v is not None},'selection_feedback':False})
        dump(folder/'references.json',refs)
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
        log('run_finished',{'phase':'complete','winner':best_idx,'winner_method':best_method,'validation_score':best,'baseline_score':baseline_score,'vs_or_baseline':journal.comparable_delta(best,baseline_score),'holdout_feasible':sum(bool(x['selected']['feasible']) for x in final),'holdout_count':len(final),'aiops':recommendations,'next_direction':'Investigate holdout failures as a separate future hypothesis; do not tune and re-label reused holdout as independent.' if any(not x['selected']['feasible'] for x in final) else 'Review recorded decisions and pre-register a new hypothesis before the next run.','human_review':'pending'})
        state(folder,phase='complete',done=True,history=history,winner=best_idx,holdout=final,aiops=recommendations,validation=na,data_kind='real_customer_derived')
    except Exception as e:
        (folder/'traceback.txt').write_text(traceback.format_exc())
        try: log('run_failed',{'error':str(e),'last_phase':read(folder/'status.json').get('phase'),'artifact':'traceback.txt'})
        finally: state(folder,phase='failed',done=True,error=str(e))
