"""Review a bounded analysis override without mutating either training StudySpec."""
import hashlib,json,shutil,subprocess
from pathlib import Path
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_action_evaluation_20261204'
q=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_mesa_20261204'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=release,text=True).strip()=='b15ee962a0ad0cd45c8f3a8e7101845503ec4022'
accounting=subprocess.check_output(['sacct','-X','-j','9012559','-n','-P','--format=State,ExitCode'],text=True).strip()
assert accounting=='FAILED|1:0'
history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P','--format=JobID,JobName%100,State'],text=True)
assert 'ca3-prefix-native-gate-v2' not in history
gate=q/'prefix_process_gate_v2_20261204';gate.mkdir(exist_ok=False)
(gate/'manifest').mkdir()
shutil.copyfile(q/'telemetry_plan/intervention_manifest.tsv',gate/'manifest/intervention_manifest.tsv')
donor=json.loads((q/'telemetry_plan/study_manifest.json').read_text())
production=json.loads((release/'hpc_runs/studies/ca3_action_transport_80_20261113.study.json').read_text())
protocol=dict(production['telemetry']['intervention'])
protocol.update(max_sources=3,targets_per_source=2,repeats=2,physical_horizon=64,prefix_cap=128,
                decision_cap=25000,target_frames=donor['intervention']['target_frames'])
override=dict(schema='intrmotiv/analysis-qualification-override/v1',qualification_only=True,
              donor_study_sha256=donor['study_sha256'],
              production_study_sha256='337e1f96d640092920e6c15be41892fdb795edefc7f10f16e05d19f974230571',
              intervention=protocol,discovery_seeds=8,
              scope='Native common-prefix and cross-process merge mechanics; no training or efficacy comparison')
override_hash=hashlib.sha256(json.dumps(override,sort_keys=True,separators=(',',':')).encode()).hexdigest()
donor.update(intervention=protocol,analysis_qualification_override=override,analysis_protocol_sha256=override_hash)
(gate/'manifest/study_manifest.json').write_text(json.dumps(donor,indent=2)+'\n')
files=[root/'ca3_prefix_native_gate_v2.py',root/'ca3_prefix_native_gate_v2.sbatch',gate/'manifest/study_manifest.json',gate/'manifest/intervention_manifest.tsv']
subprocess.run(['bash','-n',str(files[1])],check=True)
command=['sbatch','--parsable','--output',str(gate/'slurm-%j.out'),'--error',str(gate/'slurm-%j.err'),str(files[1])]
review=dict(runtime_commit='b15ee962a0ad0cd45c8f3a8e7101845503ec4022',
    prior_job='9012559',prior_failure='Guard rejected legacy graph-derived qualification protocol before native collection',
    analysis_protocol_override=override,analysis_protocol_sha256=override_hash,command=command,
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(gate/'submission_review.json').write_text(json.dumps(review,indent=2)+'\n')
print(json.dumps(review,indent=2),flush=True)
receipt=subprocess.check_output(command,text=True).strip();assert receipt.split(';')[0].isdigit()
(gate/'receipt.txt').write_text(receipt+'\n');print('Native prefix v2 qualification receipt:',receipt)
