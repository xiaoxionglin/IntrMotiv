"""Encode the existing fixed sensory panel once; no new native rollout."""
import csv,json,os,subprocess,sys
from pathlib import Path
assert os.environ.get('SLURM_JOB_ID')
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_composition_analysis_20261204'
base=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113'
q=base/'qualification_mesa_20261204'
out=base/'composition_diagnostic_20261204'
rows=list(csv.DictReader((q/'telemetry_plan/intervention_manifest.tsv').open(),delimiter='\t'))
row=next(row for row in rows if row['condition']=='ACTQM_TAG_R2')
command=[sys.executable,'-m','sf_working_directories.IntrMotiv.evaluation.ca3_action_prediction',
 '--study',str(release/'hpc_runs/studies/ca3_action_transport_qualification_mesa_20261204.study.json'),
 '--run-dir',row['run_dir'],'--checkpoint',row['checkpoint'],'--panel',str(q/'field_smoke/common_panel.npz'),
 '--output',str(out/'export_prediction.json'),'--export-encoded-panel',str(out/'encoded_panel.npz'),
 '--horizons','1','--source-stride','64','--train-episodes','0','1',
 '--test-episodes',*[str(value) for value in range(2,12)]]
(out/'export_command.json').write_text(json.dumps(command,indent=2)+'\n')
subprocess.run(command,cwd=release,check=True)
from sf_working_directories.IntrMotiv.evaluation.action_composition_probe import load_encoded
_,meta=load_encoded(out/'encoded_panel.npz')
(out/'encoded_certificate.json').write_text(json.dumps(meta,indent=2)+'\n')
print('Frozen pose-free panel exported and digest verified.')
