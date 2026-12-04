import hashlib,json,subprocess,sys
from pathlib import Path
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
base=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/composition_diagnostic_20261204'
out=base/'context_diagnostic';batch=root/'ca3_context_diagnostic.sbatch'
subprocess.run(['bash','-n',str(batch)],check=True)
assert subprocess.check_output(['sacct','-X','-j','9013914','-n','-P','--format=State,ExitCode'],text=True).strip()=='COMPLETED|0:0'
command=['sbatch','--parsable','--output',str(out/'slurm-%j.out'),'--error',str(out/'slurm-%j.err'),str(batch)]
review=dict(command=command,scope='Read-only post-hoc evaluation of 20 existing frozen predictors; zero optimizer steps or production runs',
 files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (batch,out/'posthoc_protocol.json')})
if '--submit' not in sys.argv:
 with (out/'submission_review.json').open('x') as stream:json.dump(review,stream,indent=2)
 print(json.dumps(review,indent=2))
else:
 assert review==json.loads((out/'submission_review.json').read_text())
 history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
 assert 'ca3-known-static-context-20' not in history
 with (out/'submission_started.json').open('x') as stream:json.dump(review,stream)
 receipt=subprocess.check_output(command,text=True).strip();assert receipt.split(';')[0].isdigit()
 (out/'receipt.txt').write_text(receipt+'\n');print(receipt)
