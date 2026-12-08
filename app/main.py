import threading,uuid,io,zipfile,os
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,StreamingResponse,Response
from pydantic import BaseModel,Field
from typing import Literal
from app.harness import ROOT,run,config,read,state

from app.problem import load_real_splits
from app import journal, dataset_profile as dp, fleet_experiment as fe, fleet_selection as fs, objective_experiment as oe, local_experiment as le
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app):
    journal.initialize(ROOT)
    journal.import_local_legacy(ROOT)
    journal.recover_interrupted(ROOT)
    dp.recover(ROOT)
    fe.recover(ROOT)
    fs.recover(ROOT)
    oe.recover(ROOT)
    le.recover(ROOT)
    yield
app=FastAPI(title='Scientific Logistics Harness',version=journal.VERSION,lifespan=lifespan); lock=threading.Lock(); active=None
class Request(BaseModel):
    mode:Literal['audit','demo','metal','agent']='demo'
    budget:float=Field(default=5,ge=0.5,le=180)
    steps:int=Field(default=12,ge=1,le=300)
    iterations:int=Field(default=2,ge=0,le=5)
    seed:int=Field(default=42,ge=0,le=100000)
    ack_travel_only:bool=False
    hypothesis:str=Field(default='',max_length=4000)
    parent_run_id:str|None=Field(default=None,max_length=12)
class Review(BaseModel):
    event_seq:int=Field(ge=1)
    verdict:Literal['agree','question','revise','defer']
    reviewer:str=Field(min_length=1,max_length=100)
    rationale:str=Field(min_length=1,max_length=4000)
    next_hypothesis:str=Field(default='',max_length=4000)

@app.get('/journal')
def get_journal(run_id:str|None=None): return {'app_version':journal.VERSION,'events':journal.events(ROOT,run_id)}

@app.get('/journal/export')
def export_journal(format:Literal['jsonl','md']='md',run_id:str|None=None):
    rows=journal.events(ROOT,run_id)
    return Response(journal.markdown(rows) if format=='md' else journal.jsonl(rows),media_type='text/markdown' if format=='md' else 'application/x-ndjson',headers={'Content-Disposition':f'attachment; filename="development_history.{format}"'})

@app.post('/journal/reviews',status_code=201)
def add_review(review:Review):
    target=next((e for e in journal.events(ROOT) if e['seq']==review.event_seq),None)
    if not target or target['kind'] not in ('iteration_decision','run_finished','run_failed','run_interrupted','retrospective_assessment','version_registered','preflight_decision','profile_finished','profile_failed','profile_interrupted','fleet_baseline_finished','fleet_baseline_failed','fleet_baseline_interrupted','selection_decision','selection_failed','selection_interrupted','selection_frozen','objective_finished','objective_failed','objective_interrupted','local_finished','local_failed','local_interrupted','neural_finished','neural_failed'):
        raise HTTPException(404,'Reviewable journal event not found')
    if not review.reviewer.strip() or not review.rationale.strip(): raise HTTPException(422,'Reviewer and rationale are required')
    journal.append(ROOT,'human_review',review.model_dump()|{'target_version':target['version'],'scientific_gate_unchanged':True},run_id=target['run_id'],iteration=target['iteration'],version=target['version'],origin='human')
    return {'saved':True}

class ProfileRequest(BaseModel):
    revision:str=Field(default=dp.DEFAULT_REVISION,pattern=r'^[0-9a-f]{40}$')
    accept_noncommercial:bool=False

@app.post('/profiles',status_code=202)
def start_profile(req:ProfileRequest):
    global active
    if not req.accept_noncommercial: raise HTTPException(422,'Review and accept dataset license first')
    with lock:
        if active and active.is_alive(): raise HTTPException(409,'One profile or experiment at a time')
        pid=uuid.uuid4().hex[:12]; folder=dp.profile_dir(ROOT,pid); folder.mkdir(parents=True)
        dp.atomic(folder/'status.json',{'profile_id':pid,'version':journal.VERSION,'phase':'queued','done':False})
        active=threading.Thread(target=dp.run_profile,args=(ROOT,os.getenv('DATA_DIR','data'),pid,req.revision),daemon=True);active.start()
        return {'profile_id':pid}

@app.get('/profiles')
def profiles():
    return [dp.read(p) for p in sorted((ROOT/'dataset_profiles').glob('*/status.json'),key=lambda p:p.stat().st_mtime,reverse=True)]

def profile_folder(pid):
    try: p=dp.profile_dir(ROOT,pid)
    except ValueError: raise HTTPException(404)
    if not (p/'status.json').is_file(): raise HTTPException(404)
    return p

@app.get('/profiles/{pid}')
def profile(pid:str):
    p=profile_folder(pid); s=dp.read(p/'status.json')
    if (p/'dataset_profile.json').exists(): s['report']=dp.read(p/'dataset_profile.json')
    return s

@app.get('/profiles/{pid}/download')
def profile_download(pid:str):
    p=profile_folder(pid)
    if not dp.read(p/'status.json').get('done'): raise HTTPException(409,'profile still active')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for f in p.iterdir():
            if f.is_file() and not f.name.endswith('.tmp'): z.write(f,f.name)
        rows=journal.events(ROOT,pid);z.writestr('development_journal.jsonl',journal.jsonl(rows));z.writestr('development_journal.md',journal.markdown(rows))
    buf.seek(0);return StreamingResponse(buf,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="profile_{pid}.zip"'})

@app.get('/health')
def health(): return {'status':'ok'}
@app.get('/datasets')
def datasets():
    try:
        data=load_real_splits(os.getenv('DATA_DIR','data'))
        splits=data.get('splits',{}) if isinstance(data,dict) else {}
        if not isinstance(splits,dict): splits={}
        return {'ready':True,'revision':data.get('revision') if isinstance(data,dict) else None,'attribution':data.get('attribution') if isinstance(data,dict) else None,'splits':{k:[{'id':p.get('id','invalid'),'region':p.get('region'),'stops':len(p['nodes'])-1 if isinstance(p.get('nodes'),list) else None,'source':p.get('source')} for p in cases if isinstance(p,dict)] for k,cases in splits.items() if isinstance(cases,list)},'note':'File loaded only. Gate 0 must pass before optimization.'}
    except Exception as e: return {'ready':False,'error':str(e)}
@app.post('/runs',status_code=202)
def start(req:Request):
    global active
    # Gate 0 logs missing/invalid dataset instead of rejecting before evidence is persisted.
    with lock:
        if active and active.is_alive(): raise HTTPException(409,'One experiment at a time')
        if req.parent_run_id and not any(e['run_id']==req.parent_run_id for e in journal.events(ROOT)): raise HTTPException(422,'Unknown parent run')
        rid=uuid.uuid4().hex[:12]; folder=ROOT/rid; folder.mkdir(parents=True,exist_ok=True); cfg=config(rid,**req.model_dump()); state(folder,phase='queued',done=False,config=cfg,history=[])
        active=threading.Thread(target=run,args=(cfg,),daemon=True); active.start(); return {'run_id':rid}
def folder_for(rid):
    if len(rid)!=12 or any(c not in '0123456789abcdef' for c in rid): raise HTTPException(404)
    p=ROOT/rid
    if not (p/'status.json').is_file(): raise HTTPException(404)
    return p
@app.get('/runs')
def list_runs():
    return [{'run_id':p.name,'phase':read(p/'status.json').get('phase')} for p in sorted(ROOT.glob('*'),key=lambda x:x.stat().st_mtime,reverse=True) if (p/'status.json').is_file()]
@app.get('/runs/{rid}')
def get(rid:str): return read(folder_for(rid)/'status.json')
@app.get('/runs/{rid}/iterations/{idx}')
def iteration(rid:str,idx:int):
    p=folder_for(rid)/f'iteration_{idx:03}'
    if not p.is_dir(): raise HTTPException(404)
    return {f.name:(read(f) if f.suffix=='.json' else f.read_text()) for f in p.iterdir() if f.suffix in ('.json','.diff','.py')}
@app.get('/runs/{rid}/report/{idx}')
def report(rid:str,idx:int):
    p=folder_for(rid); result={}
    for name in ('spatial','vlm'):
        f=p/f'eu_{idx}_{name}.json'
        if f.exists(): result[name]=read(f)
    return result
@app.get('/runs/{rid}/download')
def download(rid:str):
    p=folder_for(rid)
    if not read(p/'status.json').get('done'): raise HTTPException(409,'run still active')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for f in p.rglob('*'):
            if f.is_file(): z.write(f,f.relative_to(p))
        rows=journal.events(ROOT,rid)
        z.writestr('development_journal.jsonl',journal.jsonl(rows))
        z.writestr('development_journal.md',journal.markdown(rows))
        # Native checkpoint is written into the shared per-run directory.
    buf.seek(0); return StreamingResponse(buf,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="{rid}.zip"'})


class FleetRequest(BaseModel):
    profile_id:str=Field(pattern=r'^[0-9a-f]{12}$')
    scope:Literal['smoke','all']='smoke'
    budget:float=Field(default=5,ge=0.5,le=180)
    seed:int=Field(default=42,ge=0,le=100000)
    accept_noncommercial:bool=False

@app.get('/fleet/readiness')
def fleet_readiness():return fe.readiness(ROOT)

@app.get('/fleet/runs')
def fleet_runs():return [dp.read(p) for p in sorted((ROOT/'fleet_runs').glob('*/status.json'),key=lambda p:p.stat().st_mtime,reverse=True)]

@app.post('/fleet/runs',status_code=202)
def start_fleet(req:FleetRequest):
    global active
    if not req.accept_noncommercial:raise HTTPException(422,'Review and accept dataset license first')
    with lock:
        if active and active.is_alive():raise HTTPException(409,'One profile or experiment at a time')
        if not any(x['profile_id']==req.profile_id and x['ready'] for x in fe.readiness(ROOT)['profiles']):raise HTTPException(422,'Fleet-v2 profile files missing or wrong revision; run full profile if necessary')
        rid=uuid.uuid4().hex[:12];p=fe.folder(ROOT,rid);p.mkdir(parents=True)
        dp.atomic(p/'status.json',{'run_id':rid,'phase':'queued','done':False,'processed':0,'total':len(fe.plan(req.scope)),'results':[]})
        active=threading.Thread(target=fe.run,args=(ROOT,rid,req.profile_id,req.scope,req.budget,req.seed),daemon=True);active.start()
        return {'run_id':rid}

def fleet_folder(rid):
    try:p=fe.folder(ROOT,rid)
    except ValueError:raise HTTPException(404)
    if not (p/'status.json').is_file():raise HTTPException(404)
    return p

@app.get('/fleet/runs/{rid}')
def get_fleet(rid:str):return dp.read(fleet_folder(rid)/'status.json')

@app.get('/fleet/runs/{rid}/download')
def download_fleet(rid:str):
    p=fleet_folder(rid)
    if not dp.read(p/'status.json').get('done'):raise HTTPException(409,'run still active')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for f in p.rglob('*'):
            if f.is_file() and not f.name.endswith('.tmp'):z.write(f,f.relative_to(p))
        rows=journal.events(ROOT,rid);z.writestr('development_journal.jsonl',journal.jsonl(rows));z.writestr('development_journal.md',journal.markdown(rows))
    buf.seek(0);return StreamingResponse(buf,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="fleet_{rid}.zip"'})

class SelectionRequest(BaseModel):
    run_id:str=Field(pattern=r'^[0-9a-f]{12}$')
    accept_noncommercial:bool=False

class FreezeRequest(BaseModel):
    proposal_sha256:str=Field(pattern=r'^[0-9a-f]{64}$')
    reviewer:str=Field(min_length=1,max_length=100)
    rationale:str=Field(min_length=1,max_length=4000)
    acknowledge_exploratory:bool=False

@app.get('/fleet/selection/plan')
def selection_plan():return fs.plan()

@app.get('/fleet/selection/sources')
def selection_sources():return fs.available_runs(ROOT)

@app.get('/fleet/selection/frozen')
def selection_frozen():return {'manifest':fs.frozen(ROOT)}

@app.get('/fleet/selection/runs')
def selection_runs():
    return [dp.read(p) for p in sorted((ROOT/'fleet_selections').glob('*/status.json'),key=lambda p:p.stat().st_mtime,reverse=True)]

@app.post('/fleet/selection/runs',status_code=202)
def start_selection(req:SelectionRequest):
    global active
    if not req.accept_noncommercial:raise HTTPException(422,'Review and accept dataset license first')
    with lock:
        if active and active.is_alive():raise HTTPException(409,'One experiment at a time')
        if fs.frozen(ROOT):raise HTTPException(409,'Dataset already frozen')
        try:fs.validate_run(ROOT,req.run_id)
        except (ValueError,OSError,KeyError) as e:raise HTTPException(422,str(e))
        sid=uuid.uuid4().hex[:12];p=fs.folder(ROOT,sid);p.mkdir(parents=True)
        dp.atomic(p/'status.json',{'selection_id':sid,'run_id':req.run_id,'phase':'queued','done':False,'processed':0,'total':len(fs.plan()['rows'])})
        active=threading.Thread(target=fs.run,args=(ROOT,sid,req.run_id),daemon=True);active.start();return {'selection_id':sid}

def selection_folder(sid):
    try:p=fs.folder(ROOT,sid)
    except ValueError:raise HTTPException(404)
    if not (p/'status.json').is_file():raise HTTPException(404)
    return p

@app.get('/fleet/selection/runs/{sid}')
def get_selection(sid:str):return dp.read(selection_folder(sid)/'status.json')

@app.post('/fleet/selection/runs/{sid}/freeze',status_code=201)
def freeze_selection(sid:str,req:FreezeRequest):
    selection_folder(sid)
    if not req.acknowledge_exploratory:raise HTTPException(422,'Acknowledge EU is exploratory and not blind')
    with lock:
        if active and active.is_alive():raise HTTPException(409,'One experiment at a time')
        try:return fs.freeze(ROOT,sid,req.proposal_sha256,req.reviewer,req.rationale)
        except (ValueError,OSError,KeyError) as e:raise HTTPException(409,str(e))

@app.get('/fleet/selection/runs/{sid}/download')
def download_selection(sid:str):
    p=selection_folder(sid)
    if not dp.read(p/'status.json').get('done'):raise HTTPException(409,'selection active')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for f in p.iterdir():
            if f.is_file() and not f.name.endswith('.tmp'):z.write(f,f.name)
        m=fs.frozen(ROOT)
        if m and m['selection_id']==sid:z.writestr('frozen_dataset.json',__import__('json').dumps(m,ensure_ascii=False,indent=2))
        rows=journal.events(ROOT,sid);z.writestr('development_journal.jsonl',journal.jsonl(rows));z.writestr('development_journal.md',journal.markdown(rows))
    buf.seek(0);return StreamingResponse(buf,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="selection_{sid}.zip"'})

class ObjectiveRequest(BaseModel):
    scope:Literal['controlled','na_validation','na_development']='controlled'
    budget:float=Field(default=5,ge=.5,le=180)
    seed:int=Field(default=42,ge=0,le=100000)
    accept_noncommercial:bool=False

@app.get('/fleet/objective/readiness')
def objective_readiness():return oe.readiness(ROOT)

@app.get('/fleet/objective/runs')
def objective_runs():
    return [dp.read(p) for p in sorted((ROOT/'objective_runs').glob('*/status.json'),key=lambda p:p.stat().st_mtime,reverse=True)]

@app.post('/fleet/objective/runs',status_code=202)
def start_objective(req:ObjectiveRequest):
    global active
    with lock:
        if active and active.is_alive():raise HTTPException(409,'One experiment at a time')
        if req.scope!='controlled':
            if not req.accept_noncommercial:raise HTTPException(422,'Review and accept dataset license first')
            ready=oe.readiness(ROOT)
            if not ready['ready']:raise HTTPException(422,ready.get('error','Frozen NA files missing'))
        rid=uuid.uuid4().hex[:12];p=oe.folder(ROOT,rid);p.mkdir(parents=True)
        dp.atomic(p/'status.json',{'run_id':rid,'phase':'queued','done':False,'processed':0,'total':0,'results':[]})
        active=threading.Thread(target=oe.run,args=(ROOT,rid,req.scope,req.budget,req.seed),daemon=True);active.start();return {'run_id':rid}

def objective_folder(rid):
    try:p=oe.folder(ROOT,rid)
    except ValueError:raise HTTPException(404)
    if not (p/'status.json').is_file():raise HTTPException(404)
    return p

@app.get('/fleet/objective/runs/{rid}')
def get_objective(rid:str):return dp.read(objective_folder(rid)/'status.json')

@app.get('/fleet/objective/runs/{rid}/download')
def download_objective(rid:str):
    p=objective_folder(rid)
    if not dp.read(p/'status.json').get('done'):raise HTTPException(409,'objective run active')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for f in p.rglob('*'):
            if f.is_file() and not f.name.endswith('.tmp'):z.write(f,f.relative_to(p))
        rows=journal.events(ROOT,rid);z.writestr('development_journal.jsonl',journal.jsonl(rows));z.writestr('development_journal.md',journal.markdown(rows))
    buf.seek(0);return StreamingResponse(buf,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="objective_{rid}.zip"'})


class LocalRequest(BaseModel):
    scope:Literal['controlled','regression','na_validation','na_development']='controlled'
    mode:Literal['wall','evaluations']='evaluations'
    limit:float=Field(default=10000,gt=0,le=5000000)
    seeds:list[int]=Field(default_factory=lambda:[42],min_length=1,max_length=5)
    accept_noncommercial:bool=False

@app.get('/fleet/local/readiness')
def local_readiness():return le.readiness(ROOT)

@app.get('/fleet/local/runs')
def local_runs():return [dp.read(p) for p in sorted((ROOT/'local_runs').glob('*/status.json'),key=lambda p:p.stat().st_mtime,reverse=True)]

@app.post('/fleet/local/runs',status_code=202)
def start_local(req:LocalRequest):
    global active
    if (req.mode=='wall' and not .5<=req.limit<=180) or (req.mode=='evaluations' and (req.limit!=int(req.limit) or req.limit<100)) or len(set(req.seeds))!=len(req.seeds) or any(not 0<=s<=100000 for s in req.seeds):raise HTTPException(422,'Invalid budget or seeds')
    with lock:
        if active and active.is_alive():raise HTTPException(409,'One experiment at a time')
        if req.scope!='controlled':
            if not req.accept_noncommercial:raise HTTPException(422,'Review and accept dataset license first')
            ready=le.readiness(ROOT)
            if not ready['ready']:raise HTTPException(422,ready.get('error','Frozen NA files missing'))
        rid=uuid.uuid4().hex[:12];p=le.folder(ROOT,rid);p.mkdir(parents=True)
        dp.atomic(p/'status.json',{'run_id':rid,'phase':'queued','done':False,'processed':0,'total':0,'results':[]})
        active=threading.Thread(target=le.run,args=(ROOT,rid,req.scope,req.mode,req.limit,req.seeds),daemon=True);active.start();return {'run_id':rid}

def local_folder(rid):
    try:p=le.folder(ROOT,rid)
    except ValueError:raise HTTPException(404)
    if not (p/'status.json').is_file():raise HTTPException(404)
    return p

@app.get('/fleet/local/runs/{rid}')
def get_local(rid:str):return dp.read(local_folder(rid)/'status.json')

@app.get('/fleet/local/runs/{rid}/download')
def download_local(rid:str):
    p=local_folder(rid)
    if not dp.read(p/'status.json').get('done'):raise HTTPException(409,'local run active')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for f in p.rglob('*'):
            if f.is_file() and not f.name.endswith('.tmp'):z.write(f,f.relative_to(p))
        rows=journal.events(ROOT,rid);z.writestr('development_journal.jsonl',journal.jsonl(rows));z.writestr('development_journal.md',journal.markdown(rows))
    buf.seek(0);return StreamingResponse(buf,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="local_{rid}.zip"'})

from app import neural_api as na
class NeuralRequest(BaseModel):
    scope:Literal['controlled','train','smoke','na_validation','rollout_controlled','rollout_train','rollout_smoke','rollout_validation','portfolio_smoke','portfolio_validation','selector_train','selector_smoke','selector_validation']='controlled'
    mode:Literal['wall','evaluations']='evaluations'
    limit:float=Field(default=1000000,gt=0,le=5000000)
    seed:int=Field(default=42,ge=0,le=100000)
    topk:int=Field(default=4,ge=1,le=64)
    steps:int=Field(default=2000,ge=1,le=5000)
    model_run_id:str|None=Field(default=None,pattern=r'^[0-9a-f]{12}$')
    selector_run_id:str|None=Field(default=None,pattern=r'^[0-9a-f]{12}$')
    accept_noncommercial:bool=False
@app.get('/fleet/neural/readiness')
def neural_readiness():return na.readiness(ROOT)
@app.get('/fleet/neural/runs')
def neural_runs():return na.runs(ROOT)
@app.post('/fleet/neural/runs',status_code=202)
def start_neural(req:NeuralRequest):
    global active
    if (req.mode=='wall' and not .5<=req.limit<=180) or (req.mode=='evaluations' and (req.limit!=int(req.limit) or req.limit<100)):raise HTTPException(422,'Invalid budget')
    with lock:
        if active and active.is_alive():raise HTTPException(409,'One experiment at a time')
        if req.scope not in ('controlled','rollout_controlled'):
            if not req.accept_noncommercial:raise HTTPException(422,'Review and accept dataset license first')
            if not oe.readiness(ROOT)['ready']:raise HTTPException(422,'Frozen NA dataset required')
        if req.scope.startswith(('portfolio_','selector_')) and req.mode!='evaluations':raise HTTPException(422,'Portfolio requires Evaluation count mode')
        if req.scope.startswith('selector_') and int(req.limit)%4:raise HTTPException(422,'Selector cap must be divisible by four')
        if req.scope in ('selector_smoke','selector_validation') and not req.selector_run_id:raise HTTPException(422,'Select completed Selector Train run')
        if req.scope in ('smoke','na_validation','rollout_train','rollout_smoke','rollout_validation','portfolio_smoke','portfolio_validation','selector_train','selector_smoke','selector_validation') and not req.model_run_id:raise HTTPException(422,'Select completed NA training run')
        h=na.worker_health()
        if not h['ready']:raise HTTPException(422,str(h))
        rid=uuid.uuid4().hex[:12];p=na.folder(ROOT,rid);p.mkdir(parents=True)
        dp.atomic(p/'status.json',{'run_id':rid,'phase':'queued','done':False,'processed':0,'total':0,'results':[],'config':req.model_dump()})
        payload=req.model_dump(exclude={'accept_noncommercial'});active=threading.Thread(target=na.dispatch,args=(ROOT,rid,payload),daemon=True);active.start();return {'run_id':rid}
def neural_folder(rid):
    try:p=na.folder(ROOT,rid)
    except ValueError:raise HTTPException(404)
    if not (p/'status.json').is_file():raise HTTPException(404)
    return p
@app.get('/fleet/neural/runs/{rid}')
def get_neural(rid:str):return dp.read(neural_folder(rid)/'status.json')
@app.get('/fleet/neural/runs/{rid}/download')
def download_neural(rid:str):
    p=neural_folder(rid)
    if not dp.read(p/'status.json').get('done'):raise HTTPException(409,'neural run active')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for f in p.rglob('*'):
            if f.is_file() and not f.name.endswith('.tmp'):z.write(f,f.relative_to(p))
        rows=journal.events(ROOT,rid);z.writestr('development_journal.jsonl',journal.jsonl(rows));z.writestr('development_journal.md',journal.markdown(rows))
    buf.seek(0);return StreamingResponse(buf,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="neural_{rid}.zip"'})
