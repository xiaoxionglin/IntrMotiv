import hashlib,json,subprocess,sys
from pathlib import Path
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_action_evaluation_20261204'
out=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_mesa_20261204/field_render_gate_v2_20261204'
batch=root/'ca3_field_render_gate_v2.sbatch'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip()=='3fd3e298eeeb22f546538fd3c00a06c296d938c0'
subprocess.run(['bash','-n',str(batch)],check=True)
command=['sbatch','--parsable','--output',str(out/'slurm-%j.out'),'--error',str(out/'slurm-%j.err'),str(batch)]
review=dict(command=command,prior_job='9014445',revision='Visual review: distinguish archived walls from unvisited floor; integer DG ticks; 150-DPI graph PNG',scope='Existing qualification artifacts only; no native rollout or fitting',
 files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (batch,root/'ca3_field_render_gate_v2.py')})
if '--submit' not in sys.argv:
 out.mkdir(exist_ok=False)
 (out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
 print(json.dumps(review,indent=2))
else:
 assert review==json.loads((out/'review.json').read_text())
 history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
 assert 'ca3-field-render-gate-v2' not in history
 with (out/'submission_started.json').open('x') as stream:json.dump(review,stream)
 receipt=subprocess.check_output(command,text=True).strip();assert receipt.split(';')[0].isdigit()
 (out/'receipt.txt').write_text(receipt+'\n');print(receipt)
