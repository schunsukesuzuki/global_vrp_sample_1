import threading,uuid,io,zipfile,os
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,StreamingResponse,Response
from pydantic import BaseModel,Field
from typing import Literal
from app.harness import ROOT,run,config,read,state

from app.problem import load_real_splits
from app import journal, dataset_profile as dp
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app):
    journal.initialize(ROOT)
    journal.import_local_legacy(ROOT)
    journal.recover_interrupted(ROOT)
    dp.recover(ROOT)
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
    if not target or target['kind'] not in ('iteration_decision','run_finished','run_failed','run_interrupted','retrospective_assessment','version_registered','preflight_decision','profile_finished','profile_failed','profile_interrupted'):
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
