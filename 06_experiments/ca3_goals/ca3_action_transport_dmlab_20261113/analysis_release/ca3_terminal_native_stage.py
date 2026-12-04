"""Print or submit one complete canonical field-to-prediction qualification."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_terminal_analysis_20261204'
q=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_mesa_20261204'
gate=q/'terminal_analysis_gate_20261204'
commit='574d555dc29ec97bf87cd3061acedca3e9652946'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip()==commit
manifest=q/'telemetry_plan/intervention_manifest.tsv'
rows=list(csv.DictReader(manifest.open(),delimiter='\t'))
index=next(i for i,row in enumerate(rows) if row['condition']=='ACTQM_TAG_R2')
command=[sys.executable,str(release/'sf_working_directories/IntrMotiv/evaluation/submit_place_field_sweep.py'),
    '--manifest',str(manifest),'--output-dir',str(gate/'evaluation'),'--row',str(index),
    '--runner',str(release/'hpc_runs/run_ca3_action_field_analysis.sh'),
    '--record-observation-panel-dir',str(gate/'evaluation/panels'),
    '--max-num-frames','10000','--cpus','4','--memory','16G','--time-limit','02:00:00',
    '--job-name-prefix','ca3-field-prediction-gate']
files=[manifest,manifest.with_name('study_manifest.json'),release/'hpc_runs/run_ca3_action_field_analysis.sh',release/'hpc_runs/ca3_action_observation_analysis.py']
review=dict(runtime_commit=commit,command=command,
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    scope='one qualification rollout and frozen sensory analysis; zero production training cells')
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
if '--submit' not in sys.argv:
    gate.mkdir(exist_ok=False)
    text=subprocess.check_output(command,cwd=release,env=env,text=True)
    (gate/'print_only.txt').write_text(text)
    (gate/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    print(text)
else:
    assert review==json.loads((gate/'review.json').read_text())
    history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
    assert 'ca3-field-prediction-gate' not in history
    with (gate/'submission_started.json').open('x') as stream:json.dump(review,stream)
    text=subprocess.check_output(command+['--submit'],cwd=release,env=env,text=True)
    (gate/'submission.log').write_text(text)
    print(text)
