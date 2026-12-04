"""Read-only health snapshot driven by the submitted production receipt."""
import collections
import csv
import datetime
import json
from pathlib import Path
import re
import subprocess

control = Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/production_20261204')
audit = json.loads((control/'submitted_audit.json').read_text())
jobs = list(csv.DictReader((control/'launcher/jobs.tsv').open(), delimiter='\t'))
parsed = json.loads((control/'parser_certificate.json').read_text())
assert len(jobs) == len(parsed['rows']) == 80
assert set(j['job_id'] for j in jobs) == set(audit['job_ids'])
accounting = subprocess.check_output(['sacct','-X','-j',','.join(audit['job_ids']),'-n','-P',
    '--format=JobID,State,Elapsed,ExitCode,Start,End'],text=True)
states = {r[0]:r[1:] for r in (line.split('|') for line in accounting.splitlines()) if r[0]}
now=datetime.datetime.now(datetime.timezone.utc)
previous=json.loads((control/'health_latest.json').read_text()) if (control/'health_latest.json').exists() else {}
prior={row['job_id']:row for row in previous.get('rows',[])}
rows=[]
for job, config in zip(jobs, parsed['rows']):
    assert job['experiment'] == config['run']
    checkpoints=list((Path(config['destination'])/'checkpoint_p0').glob('checkpoint_*.pth'))
    frames=[]
    for path in checkpoints:
        match=re.fullmatch(r'checkpoint_\d+_(\d+)\.pth',path.name)
        if match: frames.append(int(match[1]))
    errors=[]
    log=Path(job['stderr'].replace('%j',job['job_id']))
    if log.exists():
        with log.open('rb') as stream:
            stream.seek(max(0,log.stat().st_size-131072))
            tail=stream.read().decode(errors='replace')
        errors=[line[-600:] for line in tail.splitlines() if any(token in line for token in (
            'Traceback (most recent call last)', 'RuntimeError:', 'AssertionError:', 'FATAL', 'Learner update invariant'))]
    state=states.get(job['job_id'],['UNAVAILABLE'])[0].split()[0].rstrip('+')
    old=prior.get(job['job_id'],{})
    progress_at=(now.isoformat() if max(frames,default=0)>old.get('checkpoint_frames',-1) or state!=old.get('state')
                 else old.get('last_checkpoint_progress_at',now.isoformat()))
    stalled=state=='RUNNING' and (now-datetime.datetime.fromisoformat(progress_at)).total_seconds()>1200
    rows.append(dict(job_id=job['job_id'],run=config['run'],model=config['model'],seed=config['seed'],
        state=state,accounting=states.get(job['job_id']),last_checkpoint_progress_at=progress_at,stalled_checkpoint_progress=stalled,
        checkpoint_frames=max(frames,default=0),planned_frames=config['frames'],checkpoints=len(checkpoints),errors=errors))
snapshot=dict(timestamp=now.isoformat(),
    study_sha256=audit['study_sha256'],states=dict(collections.Counter(r['state'] for r in rows)),
    progressing=sum(r['checkpoint_frames']>0 for r in rows),rows=rows)
(control/'health_latest.json').write_text(json.dumps(snapshot,indent=2)+'\n')
(control/'accounting_latest.txt').write_text(accounting)
with (control/'health_history.jsonl').open('a') as stream:stream.write(json.dumps(snapshot)+'\n')
print(json.dumps({k:v for k,v in snapshot.items() if k!='rows'},indent=2))
print(json.dumps(dict(errors=[r for r in rows if r['errors']],
    stalled=[r for r in rows if r['stalled_checkpoint_progress']],
    failed_or_short=[r for r in rows if r['state'] in {'FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED'}
                     or (r['state']=='COMPLETED' and r['checkpoint_frames']<r['planned_frames'])],
    minimum_frames=min(r['checkpoint_frames'] for r in rows),
    maximum_frames=max(r['checkpoint_frames'] for r in rows)),indent=2))
