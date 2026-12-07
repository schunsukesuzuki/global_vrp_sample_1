import threading,uuid,io,zipfile
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,StreamingResponse
from pydantic import BaseModel,Field
from typing import Literal
from app.harness import ROOT,run,config,read,state

app=FastAPI(title='Scientific Logistics Harness'); lock=threading.Lock(); active=None
class Request(BaseModel):
    mode:Literal['demo','metal','agent']='demo'
    budget:float=Field(default=5,ge=0.5,le=180)
    steps:int=Field(default=12,ge=1,le=300)
    iterations:int=Field(default=2,ge=0,le=5)
    seed:int=Field(default=42,ge=0,le=100000)
@app.get('/health')
def health(): return {'status':'ok'}
@app.post('/runs',status_code=202)
def start(req:Request):
    global active
    with lock:
        if active and active.is_alive(): raise HTTPException(409,'One experiment at a time')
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
        # Native checkpoint is written into the shared per-run directory.
    buf.seek(0); return StreamingResponse(buf,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="{rid}.zip"'})
