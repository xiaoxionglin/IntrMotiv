"""Bind one dependent terminal audit to the exact 80 submitted receipts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
base=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113'
out=base/'terminal_audit_v2_20261204'
receipt=json.loads((base/'production_20261204/submitted_audit.json').read_text())
ids=receipt['job_ids'];assert len(ids)==len(set(ids))==80
prior=subprocess.check_output(['sacct','-X','-j','9012785','-n','-P','--format=State,Elapsed'],text=True).strip()
assert prior.startswith('CANCELLED') and prior.endswith('|00:00:00')
accounting=subprocess.check_output(['sacct','-X','-j',','.join(ids),'-n','-P','--format=JobID,State,ExitCode'],text=True)
states={row[0]:row[1:] for row in (line.split('|') for line in accounting.splitlines()) if row[0]}
assert set(states)==set(ids) and all(value[0] in {'RUNNING','PENDING','COMPLETED'} and value[1]=='0:0' for value in states.values())
batch=root/'ca3_terminal_audit_v2.sbatch'
subprocess.run(['bash','-n',str(batch)],check=True)
command=['sbatch','--parsable','--dependency=afterok:'+':'.join(ids),
         '--output',str(out/'slurm-%j.out'),'--error',str(out/'slurm-%j.err'),str(batch)]
review=dict(command=command,production_study_sha256=receipt['study_sha256'],prerequisite_jobs=ids,
    runtime_commit='574d555dc29ec97bf87cd3061acedca3e9652946',
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (batch,root/'ca3_terminal_audit_v2.py')},
    scope='one dependent analysis job; no training or telemetry array',
    prior_unstarted_analysis_job='9012785',correction='canonical latest-common logged window; all training/checkpoint budgets unchanged')
if '--submit' not in sys.argv:
    out.mkdir(exist_ok=False)
    (out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    (out/'prerequisite_accounting.txt').write_text(accounting)
    print(json.dumps(review,indent=2))
else:
    assert review==json.loads((out/'review.json').read_text())
    history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
    assert 'ca3-production-terminal-audit-v2' not in history
    with (out/'submission_started.json').open('x') as stream:json.dump(review,stream)
    value=subprocess.check_output(command,text=True).strip();assert value.split(';')[0].isdigit()
    (out/'receipt.txt').write_text(value+'\n');print('Terminal audit receipt:',value)
