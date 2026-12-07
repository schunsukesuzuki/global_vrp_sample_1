import os, threading, time
from pathlib import Path
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
import jax, orbax.checkpoint as ocp
from worker.policy import train,episode
from app.problem import demo,verify,validate

app=FastAPI(title='Native JAX Metal worker'); lock=threading.Lock(); models={}; root=Path(os.getenv('CHECKPOINT_DIR','artifacts')).resolve(); root.mkdir(parents=True,exist_ok=True)
class Train(BaseModel):
    run_id:str=Field(pattern=r'^[a-f0-9]{12}$'); steps:int=Field(ge=1,le=300); seed:int=Field(ge=0,le=100000)
class Predict(BaseModel):
    run_id:str=Field(pattern=r'^[a-f0-9]{12}$'); problem:dict; count:int=Field(ge=1,le=32); seed:int

def auth(token):
    if not os.getenv('WORKER_TOKEN') or token!=os.getenv('WORKER_TOKEN'): raise HTTPException(403,'worker token required')
@app.get('/health')
def health(): return {'devices':[str(x) for x in jax.devices()],'backend':jax.default_backend()}
@app.post('/train')
def training(req:Train,x_worker_token:str=Header(default='')):
    auth(x_worker_token)
    with lock:
        start=time.perf_counter(); params,opt,history=train([demo('NA',1000+i) for i in range(12)],req.steps,req.seed)
        path=root/req.run_id/'checkpoint'; path.parent.mkdir(parents=True,exist_ok=True); ck=ocp.PyTreeCheckpointer(); ck.save(str(path),{'params':params,'optimizer':opt}); models.clear(); models[req.run_id]=params
        return dict(checkpoint=str(path),history=history,seconds=time.perf_counter()-start,backend=jax.default_backend(),steps=req.steps,seed=req.seed,learning_rate=0.0003,width=64,layers=2)
@app.post('/predict')
def predict(req:Predict,x_worker_token:str=Header(default='')):
    auth(x_worker_token); validate(req.problem)
    with lock:
        if req.run_id not in models:
            models[req.run_id]=ocp.PyTreeCheckpointer().restore(str(root/req.run_id/'checkpoint'))['params']
        key=jax.random.key(req.seed); candidates=[]
        for sub in jax.random.split(key,req.count):
            r,_=episode(models[req.run_id],req.problem,sub); v=verify(req.problem,r)
            if v['feasible']: candidates.append(r)
        return dict(candidates=candidates,backend=jax.default_backend())
