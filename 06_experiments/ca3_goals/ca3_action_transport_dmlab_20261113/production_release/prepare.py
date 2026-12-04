"""Print-only release review of the canonical, already authorized 80-cell study."""
import argparse, csv, hashlib, json, os, shlex, shutil, subprocess, sys
from pathlib import Path
from hpc_runs.intrmotiv_study import load_study
from hpc_runs.intrmotiv_study.submission import audit_submission
from sf_working_directories.IntrMotiv.dmlab.train_hipposlam import parse_dmlab_args, register_dmlab_components
p=argparse.ArgumentParser();p.add_argument('--study-sha',required=True);p.add_argument('--runtime-commit',required=True);args=p.parse_args()
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv');r=root/'source_ca3_action_transport_20261113'
base=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113';q=base/'qualification_mesa_20261204';c=base/'production_20261204'
s=r/'hpc_runs/studies/ca3_action_transport_80_20261113.study.json';study=load_study(s)
assert study.fingerprint==args.study_sha and study.expected_runs==80 and study.study_metadata['release_ready'] is True
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=r,text=True).strip()==args.runtime_commit
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=r,text=True).strip()
# The completed native/training qualification owns all learning behavior.
subprocess.run(['git','diff','--exit-code','cfeb91c4afe7ca0e0a3b0ddaa4193067f414c69e','HEAD','--','sf_working_directories/IntrMotiv/dmlab','sample_factory'],cwd=r,check=True)
tensors=json.loads((q/'training_tensor_audit_v4.json').read_text());reload=json.loads((q/'reload_summary.json').read_text());native=json.loads((q/'evaluation_native/certificate.json').read_text());cache=json.loads((q/'cache_isolation_certificate.json').read_text())
assert tensors['passed'] and len(tensors['runs'])==8 and reload['passed'] and len(reload['rows'])==8
assert native['passed'] and native['models']==8 and native['matched_starts']>0 and cache['passed']
ids=json.loads((q/'submitted_audit.json').read_text())['job_ids']+['9012139','9012091','9012107','9012268']
accounting=subprocess.check_output(['sacct','-X','-j',','.join(ids),'--noheader','--format=JobID,State,ExitCode','-P'],text=True)
rows=[line.split('|') for line in accounting.splitlines() if line.strip()]
assert {row[0] for row in rows}==set(ids) and all(row[1:3]==['COMPLETED','0:0'] for row in rows)
c.mkdir(exist_ok=False)
(c/'prerequisite_accounting.txt').write_text(accounting)
workspace=Path(study.workspace_root).resolve(strict=True)
assert shutil.disk_usage(workspace).free>250*1024**3
(c/'workspace_capacity.txt').write_text(subprocess.check_output(['df','-h',str(workspace)],text=True))
for key in ('TMPDIR','TMP','TEMP','XDG_CACHE_HOME','TORCH_HOME','MPLCONFIGDIR','WANDB_CACHE_DIR','WANDB_DATA_DIR','WANDB_DIR'):
 path=Path(os.environ[key]).resolve();path.relative_to(workspace)
probe=c/'write_fsync_probe'
with probe.open('xb') as f:f.write(b'release write fsync check\n');f.flush();os.fsync(f.fileno())
probe.unlink()
with (c/'workflow_tests.log').open('x') as out:
 subprocess.run([sys.executable,'-m','pytest','-q','hpc_runs/test_intrmotiv_study.py','hpc_runs/test_latest_common_online.py','hpc_runs/test_ca3_action_transport_study.py','hpc_runs/test_action_memory_audit.py','sf_working_directories/IntrMotiv/tests/test_evaluation_cache_isolation.py'],cwd=r,stdout=out,stderr=subprocess.STDOUT,check=True)
command=[sys.executable,'-m','sample_factory.launcher.run','--run=hpc_runs.ca3_action_transport_80_20261113','--backend=slurm','--train_dir='+str(root/'SF_hipposlam/train_dir'),'--slurm_gpus_per_job=0','--slurm_cpus_per_job=32','--slurm_memory=64G','--slurm_timeout=48:00:00','--slurm_partition=cpu','--slurm_sbatch_template=hpc_runs/ca3_action_transport_nemo.sh','--slurm_workdir='+str(c/'launcher'),'--slurm_log_dir='+str(c/'slurm'),'--slurm_separate_stderr=True','--slurm_print_only=True']
with (c/'print_only.log').open('x') as out:subprocess.run(command,cwd=r,stdout=out,stderr=subprocess.STDOUT,check=True)
review=audit_submission(study,c/'launcher/jobs.tsv');assert review['rows']==80 and not review['job_ids']
(c/'print_only_audit.json').write_text(json.dumps(review,indent=2)+'\n')
register_dmlab_components();parsed=[]
for row in csv.DictReader((c/'launcher/jobs.tsv').open(),delimiter='\t'):
 cfg=parse_dmlab_args(argv=shlex.split(row['command']));destination=Path(cfg.train_dir)/cfg.experiment
 assert not destination.exists(),destination
 for flag in ('train_dir','dmlab_level_cache_path','wandb_dir','online_spatial_output_root','online_spatial_workspace_root'):
  Path(getattr(cfg,flag)).resolve().relative_to(workspace)
 script=Path(row['sbatch_file']).read_text();assert 'export MESA_SHADER_CACHE_DISABLE=true' in script and 'cd '+str(r) in script
 subprocess.run(['bash','-n',row['sbatch_file']],check=True)
 parsed.append(dict(run=cfg.experiment,model=cfg.ca3_action_memory,seed=cfg.seed,frames=cfg.train_for_env_steps,destination=str(destination)))
queue=subprocess.check_output(['squeue','-h','-u','fr_xl1014','-o','%i|%j|%T'],text=True)
history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-11-13','--format=JobID,JobName%100,State,ExitCode','-P'],text=True)
assert 'ACT80_' not in queue and 'ACT80_' not in history
(c/'queue_before_review.txt').write_text(queue);(c/'history_before_review.txt').write_text(history)
(c/'parser_certificate.json').write_text(json.dumps(dict(**study.provenance(),paths_resolved=True,rows=parsed),indent=2)+'\n')
files=[s,r/'hpc_runs/ca3_action_transport_nemo.sh',q/'training_tensor_audit_v4.json',q/'reload_summary.json',q/'evaluation_native/certificate.json',q/'cache_isolation_certificate.json']
release=dict(**study.provenance(),runtime_commit=args.runtime_commit,qualified_training_commit='cfeb91c4afe7ca0e0a3b0ddaa4193067f414c69e',qualified_training_code_unchanged=True,prerequisite_jobs=ids,artifacts={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files},resource_budget=dict(partition='cpu',cpus=32,memory='64G',walltime='48:00:00'),production_cells=80)
(c/'release_review.json').write_text(json.dumps(release,indent=2)+'\n')
print(json.dumps(review,indent=2));print(json.dumps({'runtime_commit':args.runtime_commit,'production_cells':80,'prerequisites_completed':len(ids),'status':'print-only; zero production submissions'}))
