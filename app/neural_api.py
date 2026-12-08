"""API-side bridge, no JAX installed in Docker. Worker reads the shared artifacts."""
import os,re,traceback
from pathlib import Path
import httpx
from app import dataset_profile as dp, objective_experiment as oe,journal

def folder(root,rid):
    if not re.fullmatch('[a-f0-9]{12}',rid):raise ValueError('invalid neural run id')
    return Path(root)/'neural_runs'/rid

def url():return os.getenv('NATIVE_URL','http://host.docker.internal:8100').rstrip('/')
def headers():return {'X-Worker-Token':os.getenv('WORKER_TOKEN','')}
def worker_health():
    try:
        r=httpx.get(url()+'/fleet-neural/health',headers=headers(),timeout=3.);r.raise_for_status();v=r.json();return {'ready':v.get('version')=='0.7.4' and v.get('backend') in ('mlx-gpu','cpu') and not v.get('busy'),**v}
    except Exception as e:return {'ready':False,'error':f'Native v0.7.4 worker unavailable: {e}'}
def readiness(root):return {'dataset':oe.readiness(root),'worker':worker_health()}
def runs(root):return [dp.read(p) for p in sorted((Path(root)/'neural_runs').glob('*/status.json'),key=lambda p:p.stat().st_mtime,reverse=True)]
def dispatch(root,rid,payload):
    d=folder(root,rid)
    try:
        with httpx.Client(timeout=httpx.Timeout(None,connect=10.)) as c:
            r=c.post(url()+'/fleet-neural/run',json={'run_id':rid,**payload},headers=headers());r.raise_for_status()
        if not dp.read(d/'status.json').get('done'):raise ValueError('worker returned without completed shared status')
    except Exception as e:
        s=dp.read(d/'status.json');(d/'dispatch_error.txt').write_text(traceback.format_exc())
        # If worker already started, avoid racing its writes. A disconnected HTTP request may still be running.
        if s.get('phase')=='queued':
            s.update(phase='failed',done=True,error=str(e));dp.atomic(d/'status.json',s)
        journal.append(root,'neural_dispatch_error',{'error':str(e),'last_phase':s.get('phase')},run_id=rid)
