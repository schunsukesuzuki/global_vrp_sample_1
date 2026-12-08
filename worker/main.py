import os, threading, time, hashlib, json
from pathlib import Path
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from worker import graph_backend as gb
if gb.selected()=='jax-cpu':
    import jax, orbax.checkpoint as ocp
    from worker.policy import train,episode
from app.problem import verify,validate

runtime=gb.info()
app=FastAPI(title='Native Graph worker'); lock=threading.Lock(); models={}; root=Path(os.getenv('CHECKPOINT_DIR','artifacts')).resolve(); root.mkdir(parents=True,exist_ok=True)
class Train(BaseModel):
    run_id:str=Field(pattern=r'^[a-f0-9]{12}$'); steps:int=Field(ge=1,le=300); seed:int=Field(ge=0,le=100000); cases:list[dict]=Field(min_length=1,max_length=100)
class Predict(BaseModel):
    run_id:str=Field(pattern=r'^[a-f0-9]{12}$'); problem:dict; count:int=Field(ge=1,le=32); seed:int

def auth(token):
    if not os.getenv('WORKER_TOKEN') or token!=os.getenv('WORKER_TOKEN'): raise HTTPException(403,'worker token required')
@app.get('/health')
def health(): return runtime
@app.post('/train')
def training(req:Train,x_worker_token:str=Header(default='')):
    auth(x_worker_token)
    if gb.selected()!='jax-cpu':raise HTTPException(409,'Legacy endpoint requires GRAPH_BACKEND=jax-cpu')
    with lock:
        for p in req.cases:
            validate(p)
            if p.get('data_kind')!='real_customer_derived' or p.get('region')!='NA': raise HTTPException(422,'Real NA training cases required')
        start=time.perf_counter(); params,opt,history=train(req.cases,req.steps,req.seed)
        path=root/req.run_id/'checkpoint'; path.parent.mkdir(parents=True,exist_ok=True); ck=ocp.PyTreeCheckpointer(); ck.save(str(path),{'params':params,'optimizer':opt}); models.clear(); models[req.run_id]=params
        return dict(checkpoint=str(path),history=history,seconds=time.perf_counter()-start,backend=jax.default_backend(),steps=req.steps,seed=req.seed,learning_rate=0.0003,width=64,layers=2,training_cases=[{"id":p["id"],"sha256":hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()} for p in req.cases])
@app.post('/predict')
def predict(req:Predict,x_worker_token:str=Header(default='')):
    auth(x_worker_token)
    if gb.selected()!='jax-cpu':raise HTTPException(409,'Legacy endpoint requires GRAPH_BACKEND=jax-cpu')
    validate(req.problem)
    with lock:
        if req.run_id not in models:
            models[req.run_id]=ocp.PyTreeCheckpointer().restore(str(root/req.run_id/'checkpoint'))['params']
        key=jax.random.key(req.seed); candidates=[]
        for sub in jax.random.split(key,req.count):
            r,_=episode(models[req.run_id],req.problem,sub); v=verify(req.problem,r)
            if v['feasible']: candidates.append(r)
        return dict(candidates=candidates,backend=jax.default_backend())

# v0.7 native worker: API and worker must share the local artifacts bind mount.
from typing import Literal
class NeuralRequest(BaseModel):
    run_id:str=Field(pattern=r'^[0-9a-f]{12}$')
    scope:Literal['controlled','train','smoke','na_validation','rollout_controlled','rollout_train','rollout_smoke','rollout_validation','portfolio_smoke','portfolio_validation','selector_train','selector_smoke','selector_validation']
    mode:Literal['wall','evaluations']='evaluations'
    limit:float=Field(gt=0,le=5000000)
    seed:int=Field(ge=0,le=100000)
    topk:int=Field(ge=1,le=64)
    steps:int=Field(ge=1,le=5000)
    model_run_id:str|None=Field(default=None,pattern=r'^[0-9a-f]{12}$')
    selector_run_id:str|None=Field(default=None,pattern=r'^[0-9a-f]{12}$')

@app.get('/fleet-neural/health')
def neural_health(x_worker_token:str=Header(default='')):
    auth(x_worker_token)
    return {'version':'0.7.4',**runtime,'busy':lock.locked()}

@app.post('/fleet-neural/run')
def neural_run(req:NeuralRequest,x_worker_token:str=Header(default='')):
    auth(x_worker_token)
    from worker import neural_experiment as ne
    from app import dataset_profile as dp
    if (req.mode=='wall' and not .5<=req.limit<=180) or (req.mode=='evaluations' and (req.limit!=int(req.limit) or req.limit<100)):raise HTTPException(422,'invalid budget')
    if req.scope.startswith(('portfolio_','selector_')) and req.mode!='evaluations':raise HTTPException(422,'Portfolio requires Evaluation count mode')
    if req.scope.startswith('selector_') and int(req.limit)%4:raise HTTPException(422,'Selector cap must be divisible by four')
    if req.scope in ('selector_smoke','selector_validation') and not req.selector_run_id:raise HTTPException(422,'Select completed Selector Train run')
    if req.scope in ('smoke','na_validation','rollout_train','rollout_smoke','rollout_validation','portfolio_smoke','portfolio_validation','selector_train','selector_smoke','selector_validation') and not req.model_run_id:raise HTTPException(422,'trained model required')
    d=ne.folder(root,req.run_id);p=d/'status.json'
    if not p.is_file() or dp.read(p).get('phase')!='queued':raise HTTPException(422,'Queued run missing in shared artifacts; check CHECKPOINT_DIR and Docker bind mount')
    if not lock.acquire(blocking=False):raise HTTPException(409,'Native worker busy')
    try:
        if dp.read(p).get('phase')!='queued':raise HTTPException(409,'run already started')
        if req.scope.startswith('selector_'):
            from worker import selector_experiment as se
            se.run(root,req.run_id,req.scope,req.mode,req.limit,req.seed,req.topk,req.steps,req.model_run_id,req.selector_run_id)
        else:ne.run(root,req.run_id,req.scope,req.mode,req.limit,req.seed,req.topk,req.steps,req.model_run_id)
        return {'run_id':req.run_id,'phase':dp.read(p)['phase']}
    finally:lock.release()
