"""Watch the existing exact receipt; never submit, resume or retry SSH failures."""
import datetime
import json
from pathlib import Path
import subprocess
import time

ssh = ['ssh','-F','/dev/null','-o','IdentityAgent=none','-o','IdentitiesOnly=yes',
       '-o','BatchMode=yes','-o','ConnectTimeout=15','-i','/home/xiaoxiong/.ssh/id_ed25519_NEMO2_v2',
       'fr_xl1014@nemo2-login.nemo.uni-freiburg.de']
remote = '/work/classic/fr_xl1014-corridor-geometry/IntrMotiv'
health = remote+'/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/production_20261204/health_latest.json'
out = Path('/tmp/ca3_production_watch'); out.mkdir(exist_ok=True)
previous = None
for _ in range(576):
    result = subprocess.run(ssh+[f'python3 {remote}/status.py >/dev/null && cat {health}'],
                            capture_output=True,text=True,timeout=90)
    if result.returncode:
        (out/'remote_failure.txt').write_text(result.stderr)
        raise SystemExit('Remote check failed; no automatic SSH retry. Inspect remote_failure.txt; authentication errors require manual OTP.')
    snapshot=json.loads(result.stdout)
    (out/'latest.json').write_text(result.stdout)
    with (out/'history.jsonl').open('a') as stream:
        stream.write(json.dumps(snapshot)+'\n')
    rows=snapshot['rows']
    problems=[r for r in rows if r['errors'] or r['stalled_checkpoint_progress'] or r['state'] not in {'RUNNING','PENDING','COMPLETED'}
              or (r['state']=='COMPLETED' and r['checkpoint_frames']<r['planned_frames'])]
    summary=dict(utc=snapshot['timestamp'],states=snapshot['states'],
                 min_frames=min(r['checkpoint_frames'] for r in rows),max_frames=max(r['checkpoint_frames'] for r in rows))
    if problems:
        (out/'attention.json').write_text(json.dumps(problems,indent=2)+'\n')
        print(json.dumps(dict(**summary,attention=problems)),flush=True)
        raise SystemExit(2)
    if previous != snapshot['states']:
        print(json.dumps(summary),flush=True)
        previous=snapshot['states']
    if snapshot['states']=={'COMPLETED':80}:
        print('All 80 submitted production jobs completed their declared training horizon.',flush=True)
        break
    # Short intervals keep this active task interruptible; no detached scheduler.
    for _ in range(5):
        time.sleep(60)
else:
    raise SystemExit('Monitoring horizon reached; explicit audit required.')
