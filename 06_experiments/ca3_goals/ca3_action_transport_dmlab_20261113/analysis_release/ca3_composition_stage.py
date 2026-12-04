import hashlib,json,subprocess,sys
from pathlib import Path
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_composition_analysis_20261204'
out=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/composition_diagnostic_20261204'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip()=='b2b96040c17203676b9232d09ca9505acb893ca7'
state=subprocess.check_output(['sacct','-X','-j','9013729','-n','-P','--format=State,ExitCode'],text=True).strip()
assert state=='COMPLETED|0:0'
batch=root/'ca3_composition_fits.sbatch';subprocess.run(['bash','-n',str(batch)],check=True)
command=['sbatch','--parsable','--output',str(out/'fits-%j.out'),'--error',str(out/'fits-%j.err'),str(batch)]
protocol=json.loads((out/'fits/protocol.json').read_text())
assert len(protocol['fits'])==20 and protocol['study_sha256']=='337e1f96d640092920e6c15be41892fdb795edefc7f10f16e05d19f974230571'
review=dict(command=command,scope='20 fresh offline predictor fits on existing data; zero additional production DMLab runs',
 files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (batch,out/'fits/protocol.json')})
if '--submit' not in sys.argv:
 with (out/'fits_submission_review.json').open('x') as stream:json.dump(review,stream,indent=2)
 print(json.dumps(review,indent=2))
else:
 assert review==json.loads((out/'fits_submission_review.json').read_text())
 history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
 assert 'ca3-offline-composition-20' not in history
 with (out/'fits_submission_started.json').open('x') as stream:json.dump(review,stream)
 receipt=subprocess.check_output(command,text=True).strip();assert receipt.split(';')[0].isdigit()
 (out/'fits_receipt.txt').write_text(receipt+'\n');print(receipt)
