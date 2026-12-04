"""Qualify recorded geometry labels and prediction sidecar loading on a node."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

assert os.environ.get('SLURM_JOB_ID')
root = Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release = root/'source_ca3_action_evaluation_20261204'
q = root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_mesa_20261204'
out = q/'physical_strata_gate_20261204'
panel = q/'field_smoke/common_panel.npz'
strata = out/'common_panel_strata.npz'
subprocess.run([sys.executable,'-m','sf_working_directories.IntrMotiv.evaluation.physical_prediction_strata',
    '--panel',str(panel),'--lua-source',str(release/'deepmindlab_patch/game_scripts/levels/openfield_map2_fixed_loc3_noreward.lua'),
    '--output',str(strata)],cwd=release,check=True)
rows = list(csv.DictReader((q/'telemetry_plan/intervention_manifest.tsv').open(),delimiter='\t'))
reports = []
for condition in ('ACTQM_SCALAR','ACTQM_TAG_R2'):
    row = next(row for row in rows if row['condition']==condition)
    output = out/(condition+'_prediction.json')
    command = [sys.executable,'-m','sf_working_directories.IntrMotiv.evaluation.ca3_action_prediction',
        '--study',str(release/'hpc_runs/studies/ca3_action_transport_qualification_mesa_20261204.study.json'),
        '--run-dir',row['run_dir'],'--checkpoint',row['checkpoint'],'--panel',str(panel),
        '--output',str(output),'--strata',str(strata),'--horizons','1','8','64','--source-stride','32',
        '--train-episodes','0','1','--test-episodes',*[str(i) for i in range(2,12)]]
    subprocess.run(command,cwd=release,check=True)
    report=json.loads(output.read_text())
    assert report['policy_and_graph_frozen'] and report['pose_perturbation_leaves_policy_features_exact']
    assert report['physical_strata']['geometry_pose_validation']=='all recorded centers occupy archived floor cells'
    assert all(stream['horizons']==[1,8,64] for stream in report['streams'])
    reports.append(report)
assert len({r['encoded_sensory_sha256'] for r in reports})==1
certificate=dict(passed=True,models=2,scope='analysis mechanics only; geometric proximity and pose revisits, not native contacts or exact route aliasing',
    physical_context=json.loads(strata.with_suffix('.json').read_text()),
    runtime_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip())
(out/'certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
print(json.dumps(certificate,indent=2))
