"""Bounded native qualification of the common-prefix process backend."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

assert os.environ.get('SLURM_JOB_ID')
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_action_evaluation_20261204'
q=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_mesa_20261204'
out=q/'prefix_process_gate_v2_20261204'
manifest=out/'manifest/intervention_manifest.tsv'
regions=q/'evaluation_native/calibrated_target_regions.json'
rows=list(csv.DictReader(manifest.open(),delimiter='\t'))
base=next(i for i,row in enumerate(rows) if row['condition']=='ACTQM_BASE')
tag=next(i for i,row in enumerate(rows) if row['condition']=='ACTQM_TAG_R2')
tests=['test_matched_prefix_panels','test_matched_process_evaluation','test_landmark_matched_interventions',
       'test_target_control_interventions','test_action_branch_prediction','test_ca3_action_prediction','test_evaluation_cache_isolation']
subprocess.run([sys.executable,'-m','pytest','-q',*[f'sf_working_directories/IntrMotiv/tests/{name}.py' for name in tests]],cwd=release,check=True)
common=[sys.executable,'-m','sf_working_directories.IntrMotiv.evaluation.matched_process_evaluation',
        '--manifest',str(manifest),'--target-regions',str(regions),'--decision-cap','25000']
subprocess.run(common+['--row-index',str(base),'--out-dir',str(out/'discovery'),
    '--collect-prefixes','--discovery-seeds','8'],cwd=release,check=True)
panel_path=out/'discovery'/rows[base]['label_suffix']/'common_prefix_panel.json'
panel=json.loads(panel_path.read_text())
assert 5<=len(panel['starts'])<=6 and any(row['prefix'] for row in panel['starts'])
reports=[]
native_children=len(json.loads((panel_path.parent/'process_plan.json').read_text())['commands'])
for index in (base,tag):
    subprocess.run(common+['--row-index',str(index),'--out-dir',str(out/'execution'),
        '--prefix-panel',str(panel_path),'--record-sensory-branches'],cwd=release,check=True)
    report=json.loads((out/'execution'/rows[index]['label_suffix']/'intervention_summary.json').read_text())
    assert report['exact_start_verified'] and report['policy_frozen'] and report['graph_frozen']
    assert report['prefix_panel_sha256']==panel['sha256']
    assert report['rows']==report['requested_cross_scores']
    native_children+=len(json.loads((out/'execution'/rows[index]['label_suffix']/'process_plan.json').read_text())['commands'])
    reports.append(report)
training_release=root/'source_ca3_action_transport_20261113'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=training_release,text=True).strip()=='998bdcee482f4f2d899a95a02f6ae7c0dc93869c'
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=training_release,text=True).strip()
subprocess.run(['git','diff','--exit-code','998bdcee482f4f2d899a95a02f6ae7c0dc93869c','HEAD','--',
               'sf_working_directories/IntrMotiv/dmlab','sample_factory'],cwd=release,check=True)
certificate=dict(passed=True,models=2,starts=len(panel['starts']),nonempty_prefixes=sum(bool(r['prefix']) for r in panel['starts']),
    prefix_panel_sha256=panel['sha256'],native_child_processes=native_children,
    identical_factual_starts=True,own_recurrent_states_replayed_exactly=True,
    complete_cross_score_denominators=True,training_source_unchanged=True,
    analysis_protocol_sha256=hashlib.sha256(manifest.with_name('study_manifest.json').read_bytes()).hexdigest(),
    runtime_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip(),
    scope='analysis mechanics only; separate from 80 production training cells')
(out/'certificate.json').write_text(json.dumps(certificate,indent=2)+'\n')
print(json.dumps(certificate,indent=2))
