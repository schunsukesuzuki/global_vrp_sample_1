"""Persistent, append-only experiment decision journal. SQLite is stored in artifacts/.
The app never updates/deletes events; projections are reconstructed from the log.
"""
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager

VERSION = '0.7.4'
SCHEMA = 1
LEGACY_HARNESS_HASHES = {'1f0634e389a331eebc60b56edfceda627046a1800e6f90d5dbeca0c098ad07c3': '0.1', 'ce319b482e5033da6fe052065de924cc4f32aba443b967e1b954f48385f3db00': '0.2'}
SOURCE = Path(__file__).resolve().parents[1]

def utc():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def source_manifest():
    paths = [p for group in ('app','worker','scripts','frontend/src','tests','docs') for p in (SOURCE/group).rglob('*') if p.is_file() and p.suffix in ('.py','.sh','.jsx','.css','.json','.md')]
    paths += [SOURCE/p for p in ('compose.yaml','Dockerfile','requirements.txt','frontend/package.json','frontend/Dockerfile','frontend/nginx.conf') if (SOURCE/p).exists()]
    hashes = {str(p.relative_to(SOURCE)):sha(p) for p in sorted(paths)}
    # Frontend sources need not exist in API image; build copies the full manifest separately.
    bundled=SOURCE/'release_manifest.json'
    if bundled.exists():
        declared=json.loads(bundled.read_text())['files']
        hashes=declared | hashes
    return {'files':hashes,'build_sha256':hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()}

@contextmanager
def connection(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(root/'development_history.sqlite3',timeout=30)
    db.row_factory=sqlite3.Row
    try:
        db.execute('PRAGMA busy_timeout=30000')
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA synchronous=FULL')
        db.execute('''CREATE TABLE IF NOT EXISTS events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT, event_key TEXT UNIQUE,
            recorded_at TEXT NOT NULL, version TEXT NOT NULL, run_id TEXT,
            iteration INTEGER, kind TEXT NOT NULL, origin TEXT NOT NULL,
            payload TEXT NOT NULL)''')
        db.execute('CREATE INDEX IF NOT EXISTS events_run ON events(run_id,seq)')
        yield db
        db.commit()
    except BaseException:
        db.rollback(); raise
    finally: db.close()

def append(root,kind,payload,*,run_id=None,iteration=None,version=VERSION,origin='runtime',key=None):
    with connection(root) as db:
        db.execute('''INSERT INTO events(event_key,recorded_at,version,run_id,iteration,kind,origin,payload)
            VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(event_key) DO NOTHING''',
            (key,utc(),version,run_id,iteration,kind,origin,json.dumps(payload,ensure_ascii=False,allow_nan=False)))

def events(root,run_id=None):
    with connection(root) as db:
        rows=db.execute('SELECT * FROM events ORDER BY seq' if run_id is None else 'SELECT * FROM events WHERE run_id=? ORDER BY seq',() if run_id is None else (run_id,)).fetchall()
    return [{**dict(r),'payload':json.loads(r['payload'])} for r in rows]

def jsonl(rows):
    return ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)

def markdown(rows):
    lines=['# Scientific Harness — Development Journal','', 'Append-only history; recorded_at is registration time. Imported evidence is retrospective. Cross-dataset scores are not directly comparable. Human review never overrides scientific gates.','']
    for r in rows:
        lines += [f"## #{r['seq']} · v{r['version']} · {r['kind']}", f"- Recorded UTC: {r['recorded_at']}",f"- Run: {r['run_id'] or '—'} / iteration: {r['iteration'] if r['iteration'] is not None else '—'} / origin: {r['origin']}",'','```json',json.dumps(r['payload'],ensure_ascii=False,indent=2),'```','']
    return '\n'.join(lines)

def initialize(root):
    seed=SOURCE/'app/history_seed.json'
    if seed.exists():
        for e in json.loads(seed.read_text()): append(root,**e)
    build=source_manifest()
    append(root,'version_registered',{'purpose':'Predict problem-dependent algorithm performance and allocate a fixed total replay budget before search.','parent_version':'0.7.3','changes':['NA Train-only four-level budget sweep','Conjugate Bayesian performance model and grouped selector diagnostics','Posterior allocation with conservative uniform fallback','Same-cap comparison with uniform, NN-only and four standalone arms'],'not_changed':['Objective B, model weights, shared OR kernel, frozen split, EU holdout'],'source':build},key='release:'+VERSION+':'+build['build_sha256'])

def import_local_legacy(root):
    known={r['run_id'] for r in events(root) if r['run_id'] and r['kind']!='retrospective_assessment'}
    for p in sorted(Path(root).glob('*/status.json')):
        rid=p.parent.name
        if rid in known or len(rid)!=12 or any(c not in '0123456789abcdef' for c in rid): continue
        try: s=json.loads(p.read_text())
        except (OSError,ValueError): continue
        if not s.get('done'): continue
        frozen=p.parent/'frozen_harness.py'
        version=s.get('config',{}).get('app_version') or (LEGACY_HARNESS_HASHES.get(sha(frozen),'legacy-unknown') if frozen.exists() else 'legacy-unknown')
        common=dict(run_id=rid,version=version,origin='retrospective_import')
        append(root,'run_started',{'config':s.get('config'),'data_kind':s.get('data_kind','not recorded'),'source':'existing local status.json','note':'Retrospective import; original plan and start time not established.'},key=rid+':local-start',**common)
        for row in s.get('history',[]):
            idx=row.get('iteration'); append(root,'iteration_decision',{'decision':row,'note':'Imported local result; inspect original per-run evidence. No unrecorded rationale inferred.'},iteration=idx,key=rid+':local-decision:'+str(idx),**common)
        holdout=[{'id':h.get('problem',{}).get('id'),'selected':{k:h.get('selected',{}).get(k) for k in ('cost','feasible','budget_pass','errors')}} for h in s.get('holdout',[])]
        append(root,'run_finished' if s.get('phase')=='complete' else 'run_failed',{'phase':s.get('phase'),'winner':s.get('winner'),'holdout':holdout,'aiops':s.get('aiops'),'error':s.get('error'),'source':'existing local status.json'},key=rid+':local-finish',**common)

def recover_interrupted(root):
    """Single API process/worker only. Called at startup, before accepting runs."""
    for p in Path(root).glob('*/status.json'):
        try: s=json.loads(p.read_text())
        except (OSError,ValueError): continue
        if not s.get('done'):
            rid=p.parent.name; version=s.get('config',{}).get('app_version','legacy-unknown')
            append(root,'run_interrupted',{'last_phase':s.get('phase'),'reason':'API restarted before terminal status; no automatic resume or scientific result inferred.'},run_id=rid,version=version,key='interrupted:'+rid)
            s.update(phase='interrupted',done=True,error='API restarted before completion; inspect journal and start a new run.')
            tmp=p.with_suffix('.recovery.tmp'); tmp.write_text(json.dumps(s,ensure_ascii=False,indent=2)); tmp.replace(p)

def next_direction(row,incumbent_before):
    if not row.get('gate'):
        return 'Investigate failed gate or execution error using recorded evidence; retain incumbent and do not relax constraints.'
    if row.get('accepted'):
        return 'Retain candidate as incumbent; test robustness under the same frozen evaluation protocol.' if incumbent_before else 'Establish baseline; compare alternative warm starts under identical validation cases and budget.'
    return 'Retain incumbent; investigate initial-solution quality and time-to-target before increasing complexity. No strict objective improvement demonstrated.'

def comparable_delta(score,reference):
    if score is None or reference is None: return None
    return {'delta_seconds':score-reference,'improvement_pct':100*(reference-score)/reference if reference else None}
