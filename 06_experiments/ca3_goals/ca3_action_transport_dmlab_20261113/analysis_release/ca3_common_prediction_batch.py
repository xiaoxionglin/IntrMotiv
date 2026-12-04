"""One compute allocation, all terminal models, one immutable factual panel.

The existing row adapter and bounded process executor own model loading and
execution. This study-specific adapter binds their inputs and verifies the
complete common-panel comparison. It does not record another rollout.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from hpc_runs.intrmotiv_study import load_study
from hpc_runs.ca3_action_transport_analysis import validate_checkpoints


def sha256(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    from sf_working_directories.IntrMotiv.evaluation.submit_place_field_sweep import workspace_path
    study=load_study(args.study)
    root=Path(__import__('hpc_runs').__path__[0]).parent
    manifest=json.loads(args.manifest.with_name('study_manifest.json').read_text())
    if manifest['study_sha256']!=study.fingerprint:raise ValueError('Manifest and study differ')
    rows=list(csv.DictReader(args.manifest.open(),delimiter='\t'))
    selected=validate_checkpoints(study,[],rows)
    output=workspace_path(args.output_dir,'Common sensory analysis')
    panel=workspace_path(args.panel,'Common factual panel',must_exist=True)
    commands=[]
    for index,row in enumerate(rows):
        name=Path(row['run_dir']).name.removeprefix('00_')
        if name not in selected or row!=selected[name]:continue
        command=[sys.executable,str(root/'hpc_runs/ca3_action_observation_analysis.py'),
            '--manifest',str(args.manifest),'--row-index',str(index),'--panel',str(panel),
            '--output-dir',str(output/'reports')]
        commands.append(dict(index=index,command=command,output=str(output/'reports'/row['label_suffix']),
            log=str(output/'child_logs'/(row['label_suffix']+'.log'))))
    if len(commands)!=study.expected_runs or len(commands)!=80:raise ValueError('Require all 80 terminal models once')
    review=dict(**study.provenance(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        manifest_sha256=sha256(args.manifest),panel_sha256=sha256(panel),adapter_sha256=sha256(__file__),
        workers=4,commands=commands,scope='one fixed common-panel analysis job; no training or new native rollout')
    if not args.run:
        output.mkdir(parents=True,exist_ok=False)
        (output/'review.json').write_text(json.dumps(review,indent=2)+'\n')
        print(json.dumps({key:value for key,value in review.items() if key!='commands'},indent=2))
        return
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Model loading requires a compute allocation')
    if review!=json.loads((output/'review.json').read_text()):raise ValueError('Common prediction plan changed after review')
    with (output/'execution_started.json').open('x') as stream:
        json.dump(dict(job_id=os.environ['SLURM_JOB_ID'],review_sha256=sha256(output/'review.json')),stream)
    from sf_working_directories.IntrMotiv.evaluation.matched_process_evaluation import execute_plan
    execute_plan(commands,output,4)
    subprocess.run([sys.executable,'-m','hpc_runs.ca3_action_transport_analysis','--study',str(args.study),
        '--input-dir',str(output/'reports'),'--output-dir',str(output/'analysis'),'--data-regime','common',
        '--checkpoint-manifest',str(args.manifest)],cwd=root,check=True)


if __name__=='__main__':main()
