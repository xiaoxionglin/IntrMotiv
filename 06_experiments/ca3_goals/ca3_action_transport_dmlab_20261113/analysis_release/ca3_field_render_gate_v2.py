"""Render actual qualification artifacts; no new native environment or rollout."""
import csv,json,os,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
from hpc_runs.ca3_action_field_figures import render_fields,digest
from sf_working_directories.IntrMotiv.evaluation.analyze_place_field_manifest import artifact_for_suffix
assert os.environ.get('SLURM_JOB_ID')
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
q=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_mesa_20261204'
source=q/'terminal_analysis_gate_20261204/evaluation'
out=q/'field_render_gate_v2_20261204/figures'
out.mkdir(exist_ok=False)
row=next(row for row in csv.DictReader((q/'telemetry_plan/intervention_manifest.tsv').open(),delimiter='\t') if row['condition']=='ACTQM_TAG_R2')
p=artifact_for_suffix(source/'raw',row['label_suffix'])
with np.load(p,allow_pickle=False) as archive:data={key:archive[key] for key in archive.files}
data['pose_frame']=pd.read_csv(p.with_name('pose.csv'))
sidecar=source/'sensory'/row['label_suffix']/'physical_strata.json'
certified=json.loads(sidecar.read_text())
assert certified['geometry_pose_validation']=='all recorded centers occupy archived floor cells'
from sf_working_directories.IntrMotiv.evaluation.physical_prediction_strata import wall_clearance
wall_clearance(data['pose_frame'][['x','y']].to_numpy(),certified['geometry'])
data['certified_geometry']=certified['geometry']
outputs,scales=render_fields([row],[data],out)
assert len(outputs)==30
report=dict(passed=True,scope='Actual qualification fields/trajectories/stored graph; visual inspection still required',
 runtime_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
 source=str(p),source_sha256=digest(p),outputs=outputs,scale_limits=scales)
(out.parent/'certificate.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
