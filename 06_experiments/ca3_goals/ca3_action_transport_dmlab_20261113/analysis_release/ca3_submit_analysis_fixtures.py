"""Submit the reviewed common fixture and one separate integration gate once."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_action_evaluation_20261204'
base=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113'
common=base/'common_prefix_20261204'
review=json.loads((common/'review.json').read_text())
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip()==review['runtime_commit']
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=release,text=True).strip()
for path,digest in review['files'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
assert 'ca3-common-prefix-full' not in history and 'ca3-physical-strata-gate' not in history
with (common/'submission_started.json').open('x') as stream:
    json.dump(dict(review_sha256=hashlib.sha256((common/'review.json').read_bytes()).hexdigest()),stream)
env=dict(os.environ,**review['environment'],PYTHONDONTWRITEBYTECODE='1')
with (common/'submission.log').open('x') as stream:
    subprocess.run(review['command']+['--submit'],env=env,cwd=release,stdout=stream,stderr=subprocess.STDOUT,check=True)
receipts=list((common/'evaluation').glob('submission_manifest_*.tsv'))
assert len(receipts)==1
rows=list(csv.DictReader(receipts[0].open(),delimiter='\t'))
assert len(rows)==1 and rows[0]['job_id'].isdigit()
print('Common prefix fixture receipt:',rows[0]['job_id'],flush=True)

gate=base/'qualification_mesa_20261204/physical_strata_gate_20261204'
gate.mkdir(exist_ok=False)
driver=root/'ca3_physical_native_gate.py'
batch=root/'ca3_physical_native_gate.sbatch'
subprocess.run(['bash','-n',str(batch)],check=True)
command=['sbatch','--parsable','--output',str(gate/'slurm-%j.out'),'--error',str(gate/'slurm-%j.err'),str(batch)]
plan=dict(command=command,runtime_commit=review['runtime_commit'],scope='separate native analysis qualification; no training',
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (driver,batch)})
(gate/'submission_review.json').write_text(json.dumps(plan,indent=2)+'\n')
receipt=subprocess.check_output(command,text=True).strip()
assert receipt.split(';')[0].isdigit()
(gate/'receipt.txt').write_text(receipt+'\n')
print('Physical-context qualification receipt:',receipt,flush=True)
