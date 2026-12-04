"""Prepare immutable analysis inputs and print canonical submission commands."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release = root/'source_ca3_action_evaluation_20261204'
q = root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_mesa_20261204'
out = root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/common_prefix_20261204'
commit = '14b8915e645f4e09d41ebba97c103b3ef42e0990'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip() == commit
assert json.loads((q/'prefix_process_gate_v2_20261204/certificate.json').read_text())['passed']
history = subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%120,State'],text=True)
assert 'ca3-common-prefix-full' not in history
out.mkdir(exist_ok=False)
(out/'manifest').mkdir()
shutil.copyfile(q/'telemetry_plan/intervention_manifest.tsv',out/'manifest/intervention_manifest.tsv')
donor = json.loads((q/'telemetry_plan/study_manifest.json').read_text())
production = json.loads((release/'hpc_runs/studies/ca3_action_transport_80_20261113.study.json').read_text())
protocol = dict(production['telemetry']['intervention'])
protocol['target_frames'] = donor['intervention']['target_frames']
override = dict(schema='intrmotiv/analysis-fixture-protocol/v1',
    role='outcome-independent common factual starts, not a production training or efficacy cell',
    donor_study_sha256=donor['study_sha256'],
    production_study_sha256='337e1f96d640092920e6c15be41892fdb795edefc7f10f16e05d19f974230571',
    intervention=protocol,discovery_seeds=list(range(31000,31480)),
    donor='prespecified qualification BASE seed99; shared frozen DG',
    selection='first exclusive source per seed; earliest eight seeds per source; no command outcomes')
digest = hashlib.sha256(json.dumps(override,sort_keys=True,separators=(',',':')).encode()).hexdigest()
donor.update(intervention=protocol,analysis_fixture_protocol=override,analysis_protocol_sha256=digest)
(out/'manifest/study_manifest.json').write_text(json.dumps(donor,indent=2)+'\n')
rows = list(csv.DictReader((out/'manifest/intervention_manifest.tsv').open(),delimiter='\t'))
index = next(i for i,row in enumerate(rows) if row['condition']=='ACTQM_BASE')
env = dict(os.environ,INTRMOTIV_TARGET_REGIONS=str(q/'evaluation_native/calibrated_target_regions.json'),
    INTRMOTIV_PREFIX_DISCOVERY_SEEDS='480',INTRMOTIV_PREFIX_DISCOVERY_SEED_START='31000',
    INTRMOTIV_PREFIX_WORKERS='4',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    PYTHONDONTWRITEBYTECODE='1')
command = [sys.executable,str(release/'sf_working_directories/IntrMotiv/evaluation/submit_place_field_sweep.py'),
    '--manifest',str(out/'manifest/intervention_manifest.tsv'),'--output-dir',str(out/'evaluation'),
    '--row',str(index),'--runner',str(release/'sf_working_directories/IntrMotiv/evaluation/run_target_control_intervention_single.sh'),
    '--max-num-frames','250000','--cpus','8','--memory','32G','--time-limit','04:00:00',
    '--job-name-prefix','ca3-common-prefix-full']
result = subprocess.run(command,env=env,cwd=release,text=True,capture_output=True,check=True)
(out/'print_only.txt').write_text(result.stdout)
review = dict(runtime_commit=commit,analysis_protocol_sha256=digest,protocol=override,
    command=command,environment={key:value for key,value in env.items() if key.startswith('INTRMOTIV_')},
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'manifest').iterdir()},
    production_training_cells=80,additional_training_cells=0)
(out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
print(result.stdout)
print(json.dumps(review,indent=2))
