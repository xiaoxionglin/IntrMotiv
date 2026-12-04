"""Audit the completed immutable 80-cell study and prepare canonical analysis."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

assert os.environ.get('SLURM_JOB_ID')
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_terminal_analysis_20261204'
base=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113'
out=base/'terminal_audit_20261204'
study_path=release/'hpc_runs/studies/ca3_action_transport_80_20261113.study.json'
sys.path.insert(0,str(release))
from hpc_runs.intrmotiv_study import load_study
study=load_study(study_path)
assert study.fingerprint=='337e1f96d640092920e6c15be41892fdb795edefc7f10f16e05d19f974230571'
receipt=json.loads((base/'production_20261204/submitted_audit.json').read_text())
accounting=subprocess.check_output(['sacct','-X','-j',','.join(receipt['job_ids']),'-n','-P','--format=JobID,State,ExitCode'],text=True)
states={row[0]:row[1:] for row in (line.split('|') for line in accounting.splitlines()) if row[0]}
assert set(states)==set(receipt['job_ids']) and all(value==['COMPLETED','0:0'] for value in states.values())
(out/'completed_training_accounting.txt').write_text(accounting)
batch=Path(study.output_root)
commands=[
    [sys.executable,'-m','hpc_runs.intrmotiv_study.action_memory_audit',str(study_path),str(batch),'--output',str(out/'tensor_audit.json')],
    [sys.executable,'-m','hpc_runs.intrmotiv_study','render-telemetry',str(study_path),str(batch),str(out/'telemetry_plan')],
    [sys.executable,'-m','hpc_runs.intrmotiv_study','collect-online',str(study_path),str(batch),str(out/'online'),
     '--window-low','70000000','--window-high','75000000','--export-histories','--loader-backend','process'],
    [sys.executable,'-m','hpc_runs.intrmotiv_study','collect-spatial',str(study_path),
     str(root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_80_20261113/online_spatial'),str(out/'spatial'),
     '--require-complete','--include-details'],
]
(out/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
for index,command in enumerate(commands):
    with (out/f'command_{index}.log').open('x') as stream:
        subprocess.run(command,cwd=release,stdout=stream,stderr=subprocess.STDOUT,check=True)
    print('Completed canonical analysis stage',index,flush=True)
for name,count in [('analysis_manifest.tsv',112),('trajectory_manifest.tsv',40),('intervention_manifest.tsv',80)]:
    with (out/'telemetry_plan'/name).open() as stream: rows=list(csv.DictReader(stream,delimiter='\t'))
    assert len(rows)==count
    assert len({row['label_suffix'] for row in rows})==count
    if name=='intervention_manifest.tsv':
        assert all(int(row['checkpoint_frames'])>=75000000 for row in rows)
tensor=json.loads((out/'tensor_audit.json').read_text());assert tensor['passed'] and len(tensor['runs'])==80
spatial=json.loads((out/'spatial/analysis_manifest.json').read_text());assert spatial['complete'] and spatial['per_snapshot_rows']==400
certificate=dict(**study.provenance(),passed=True,training_completed=80,tensor_audit_passed=80,
    field_manifest_rows=112,trajectory_manifest_rows=40,control_manifest_rows=80,spatial_snapshots=400,
    runtime_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip(),
    scope='training/tensor completeness and online analysis only; held-out fields, sensory predictions and executed control still required')
(out/'certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
print(json.dumps(certificate,indent=2),flush=True)
