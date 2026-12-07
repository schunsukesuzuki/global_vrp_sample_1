"""Optional offline/CLI profiler. Prefer API UI if Docker is already running; do not run concurrently."""
import argparse,os,uuid
from pathlib import Path
from app.dataset_profile import run_profile,DEFAULT_REVISION

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--revision',default=DEFAULT_REVISION);p.add_argument('--repo',type=Path);p.add_argument('--accept-noncommercial',action='store_true');a=p.parse_args()
    if not a.accept_noncommercial:p.error('Review CC BY-NC 4.0 / ODbL first.')
    pid=uuid.uuid4().hex[:12];root=Path(os.getenv('ARTIFACT_DIR','artifacts')); print('Profile:',pid,flush=True)
    r=run_profile(root,Path(os.getenv('DATA_DIR','data')),pid,a.revision,a.repo);print('Read',r['raw_read_rows'],'of',r['manifest_rows'],'; output:',root/'dataset_profiles'/pid,flush=True)
    if not r['coverage_complete']: raise SystemExit(2)
if __name__=='__main__': main()
