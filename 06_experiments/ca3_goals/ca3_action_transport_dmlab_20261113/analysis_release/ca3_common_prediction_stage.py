"""One read-only common-panel analysis job after all terminal training audits."""
import hashlib,json,subprocess,sys
from pathlib import Path
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
base=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113'
release=root/'source_ca3_action_evaluation_20261204'
out=base/'production_evaluation_20261204/common_prediction'
batch=root/'ca3_common_prediction.sbatch'
certificate=json.loads((base/'terminal_audit_v2_20261204/certificate.json').read_text())
assert certificate['passed'] and certificate['training_completed']==80
assert subprocess.check_output(['sacct','-X','-j','9012787','-n','-P','--format=State,ExitCode'],text=True).strip()=='COMPLETED|0:0'
subprocess.run(['bash','-n',str(batch)],check=True)
plan=[sys.executable,str(root/'ca3_common_prediction_batch.py'),'--study',str(release/'hpc_runs/studies/ca3_action_transport_80_20261113.study.json'),
      '--manifest',str(base/'terminal_audit_v2_20261204/telemetry_plan/intervention_manifest.tsv'),
      '--panel',str(base/'qualification_mesa_20261204/field_smoke/common_panel.npz'),'--output-dir',str(out)]
if '--submit' not in sys.argv:subprocess.run(plan,cwd=release,check=True)
command=['sbatch','--parsable','--output',str(out/'slurm-%j.out'),'--error',str(out/'slurm-%j.err'),str(batch)]
review=dict(command=command,scope='80 frozen terminal models on one identical factual panel; no training or new rollout',
 files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (batch,root/'ca3_common_prediction_batch.py',out/'review.json')})
if '--submit' not in sys.argv:
 with (out/'submission_review.json').open('x') as stream:json.dump(review,stream,indent=2)
 print(json.dumps(review,indent=2))
else:
 assert review==json.loads((out/'submission_review.json').read_text())
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip()=='7a00f7d57272a5e01a7714defa01fb36960ec522'
 history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
 assert 'ca3-act80-common-prediction' not in history
 with (out/'submission_started.json').open('x') as stream:json.dump(review,stream)
 receipt=subprocess.check_output(command,text=True).strip();assert receipt.split(';')[0].isdigit()
 (out/'receipt.txt').write_text(receipt+'\n');print(receipt)
