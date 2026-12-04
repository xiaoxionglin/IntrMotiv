import hashlib,json,subprocess,sys
from pathlib import Path
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_composition_analysis_20261204'
out=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/composition_diagnostic_20261204'
commit='b2b96040c17203676b9232d09ca9505acb893ca7'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip()==commit
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=release,text=True).strip()
batch=root/'ca3_export_encoded_panel.sbatch'
subprocess.run(['bash','-n',str(batch)],check=True)
command=['sbatch','--parsable','--output',str(out/'export-%j.out'),'--error',str(out/'export-%j.err'),str(batch)]
review=dict(command=command,runtime_commit=commit,scope='one encoding analysis job, zero new rollouts or training cells',
 files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (batch,root/'ca3_export_encoded_panel.py')})
if '--submit' not in sys.argv:
 out.mkdir(exist_ok=False)
 (out/'export_review.json').write_text(json.dumps(review,indent=2)+'\n')
 print(json.dumps(review,indent=2))
else:
 assert review==json.loads((out/'export_review.json').read_text())
 history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
 assert 'ca3-encoded-panel-export' not in history
 with (out/'export_submission_started.json').open('x') as stream:json.dump(review,stream)
 receipt=subprocess.check_output(command,text=True).strip();assert receipt.split(';')[0].isdigit()
 (out/'export_receipt.txt').write_text(receipt+'\n');print(receipt)
