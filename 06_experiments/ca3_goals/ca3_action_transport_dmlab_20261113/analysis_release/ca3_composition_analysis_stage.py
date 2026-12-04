import hashlib,json,subprocess,sys
from pathlib import Path
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
out=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/composition_diagnostic_20261204'
batch=root/'ca3_composition_analysis.sbatch'
assert (out/'fits_receipt.txt').read_text().strip()=='9013914'
subprocess.run(['bash','-n',str(batch)],check=True)
command=['sbatch','--parsable','--dependency=afterok:9013914','--output',str(out/'analysis-%j.out'),'--error',str(out/'analysis-%j.err'),str(batch)]
review=dict(command=command,scope='Read-only aggregation of 20 offline fits; zero production training cells',
 files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (batch,out/'fits/protocol.json')})
if '--submit' not in sys.argv:
 with (out/'analysis_review.json').open('x') as stream:json.dump(review,stream,indent=2)
 print(json.dumps(review,indent=2))
else:
 assert review==json.loads((out/'analysis_review.json').read_text())
 history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
 assert 'ca3-offline-composition-analysis' not in history
 with (out/'analysis_submission_started.json').open('x') as stream:json.dump(review,stream)
 receipt=subprocess.check_output(command,text=True).strip();assert receipt.split(';')[0].isdigit()
 (out/'analysis_receipt.txt').write_text(receipt+'\n');print(receipt)
