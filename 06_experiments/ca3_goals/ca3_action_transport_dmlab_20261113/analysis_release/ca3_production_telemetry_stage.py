"""Seal and audit ordinary canonical field/control submissions after terminal gates.

This adapter owns no run list or evaluator. The immutable StudySpec-generated
manifests and existing submit_place_field_sweep backend own every row/command.
An exclusive marker prevents accidental retry after partial submission.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
RELEASE=ROOT/'source_ca3_action_evaluation_20261204'
COMMIT='7a00f7d57272a5e01a7714defa01fb36960ec522'
BASE=ROOT/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113'
TERMINAL=BASE/'terminal_audit_v2_20261204'
STUDY=RELEASE/'hpc_runs/studies/ca3_action_transport_80_20261113.study.json'
PREFIX=BASE/'common_prefix_20261204/evaluation/raw/ACTQM_BASE__s99__f1048576/common_prefix_panel.json'
REGIONS=BASE/'qualification_mesa_20261204/evaluation_native/calibrated_target_regions.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_receipt(receipts, rows, commands):
    if len(receipts)!=len(rows):raise ValueError('Incomplete ordinary-job receipt')
    indices=[int(row['row_index']) for row in receipts]
    ids=[row['job_id'] for row in receipts]
    if sorted(indices)!=list(range(len(rows))) or len(ids)!=len(set(ids)) or not all(i.isdigit() for i in ids):
        raise ValueError('Missing/duplicate receipt rows or job IDs')
    for receipt in receipts:
        index=int(receipt['row_index'])
        if receipt['label_suffix']!=rows[index]['label_suffix'] or shlex.split(receipt['command'])!=commands[index]:
            raise ValueError('Submitted command differs from reviewed manifest row')
    return ids


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=['fields','control'])
    parser.add_argument('--submit',action='store_true')
    args=parser.parse_args()
    sys.path.insert(0,str(RELEASE))
    from hpc_runs.intrmotiv_study import load_study
    study=load_study(STUDY)
    if study.fingerprint!='337e1f96d640092920e6c15be41892fdb795edefc7f10f16e05d19f974230571':
        raise ValueError('Production StudySpec changed')
    certificate=json.loads((TERMINAL/'certificate.json').read_text())
    if not certificate['passed'] or certificate['training_completed']!=80 or certificate['study_sha256']!=study.fingerprint:
        raise ValueError('Complete terminal training audit required')
    accounting=subprocess.check_output(['sacct','-X','-j','9012787','-n','-P','--format=State,ExitCode'],text=True).strip()
    if accounting!='COMPLETED|0:0':raise ValueError('Terminal audit job has not completed successfully')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=RELEASE,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=RELEASE,text=True).strip()
    if head!=COMMIT or dirty:raise ValueError('Analysis source differs from the qualified release')
    subprocess.run(['git','diff','--exit-code','998bdcee',COMMIT,'--','sf_working_directories/IntrMotiv/dmlab',
                    'sample_factory','hpc_runs/studies/ca3_action_transport_80_20261113.study.json'],cwd=RELEASE,check=True)
    control=args.kind=='control'
    manifest=TERMINAL/'telemetry_plan'/('intervention_manifest.tsv' if control else 'analysis_manifest.tsv')
    rows=list(csv.DictReader(manifest.open(),delimiter='\t'))
    expected=certificate['control_manifest_rows' if control else 'field_manifest_rows']
    if len(rows)!=expected or len({row['label_suffix'] for row in rows})!=expected:
        raise ValueError('Canonical manifest is incomplete or duplicated')
    out=BASE/'production_evaluation_20261204'/args.kind
    runner=RELEASE/('sf_working_directories/IntrMotiv/evaluation/run_target_control_intervention_single.sh'
                    if control else 'hpc_runs/run_ca3_action_field_analysis.sh')
    prefix='ca3-act80-'+args.kind
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MESA_SHADER_CACHE_DISABLE='true')
    # Explicitly discard inherited control settings for field jobs.
    for key in ('INTRMOTIV_COMMON_PREFIX_PANEL','INTRMOTIV_TARGET_REGIONS','INTRMOTIV_RECORD_SENSORY_BRANCHES',
                'INTRMOTIV_PREFIX_DISCOVERY_SEEDS','INTRMOTIV_PREFIX_DISCOVERY_SEED_START','INTRMOTIV_PREFIX_WORKERS'):
        env.pop(key,None)
    inputs=[STUDY,TERMINAL/'certificate.json',manifest,manifest.with_name('study_manifest.json'),runner,Path(__file__)]
    command=[sys.executable,'-m','sf_working_directories.IntrMotiv.evaluation.submit_place_field_sweep',
             '--manifest',str(manifest),'--output-dir',str(out),'--runner',str(runner),'--job-name-prefix',prefix,
             '--cpus','8' if control else '4','--memory','32G' if control else '16G',
             '--time-limit','08:00:00' if control else '02:00:00','--max-num-frames',
             str(study.telemetry['intervention']['decision_cap']) if control else '10000']
    if control:
        panel=json.loads(PREFIX.read_text())
        if panel['sha256']!='0cadd1ae7b77a7d8215da8bcc9dee8bdefc270d08c43930b9074cf399f7ae5b3':
            raise ValueError('Shared source-prefix fixture changed')
        env.update(INTRMOTIV_COMMON_PREFIX_PANEL=str(PREFIX),INTRMOTIV_TARGET_REGIONS=str(REGIONS),
                   INTRMOTIV_RECORD_SENSORY_BRANCHES='1',INTRMOTIV_PREFIX_WORKERS='4')
        inputs.extend([PREFIX,REGIONS])
    else:
        command.extend(['--record-observation-panel-dir',str(out/'panels')])
    rendered=subprocess.check_output(command,cwd=RELEASE,env=env,text=True)
    commands=[shlex.split(line) for line in rendered.splitlines() if line.startswith('sbatch ')]
    if len(commands)!=expected or any(any(part.startswith('--array') for part in c) for c in commands):
        raise ValueError('Canonical print-only command count or ordinary-job contract failed')
    review=dict(**study.provenance(),source_commit=head,rows=expected,kind=args.kind,command=command,
                source_sha256={str(path):digest(path) for path in inputs},
                printed_commands_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                control_environment={key:value for key,value in env.items() if key.startswith('INTRMOTIV_')},
                scope='Frozen evaluation only; zero production training cells')
    if not args.submit:
        out.mkdir(parents=True,exist_ok=False)
        (out/'print_only.txt').write_text(rendered)
        (out/'review.json').write_text(json.dumps(review,indent=2)+'\n')
        print(json.dumps({key:value for key,value in review.items() if key not in ['source_sha256','control_environment']},indent=2))
        return
    if review!=json.loads((out/'review.json').read_text()):raise ValueError('Plan changed after print-only review')
    if list(out.glob('submission_manifest_*.tsv')):raise ValueError('Existing canonical submission receipt; audit instead of retrying')
    history=subprocess.check_output(['sacct','-X','-u','fr_xl1014','-S','2026-12-04','-n','-P',
                                     '--format=JobID,JobName%160,State'],text=True)
    if any(line.split('|')[1].startswith(prefix) for line in history.splitlines() if '|' in line):
        raise ValueError('Existing scheduler job with this evaluation identity')
    with (out/'submission_started.json').open('x') as stream:json.dump(review,stream)
    with (out/'submission.log').open('x') as stream:
        subprocess.run(command+['--submit'],cwd=RELEASE,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    receipts=list(out.glob('submission_manifest_*.tsv'))
    if len(receipts)!=1:raise ValueError('Expected exactly one canonical submission receipt')
    ids=verify_receipt(list(csv.DictReader(receipts[0].open(),delimiter='\t')),rows,commands)
    result=dict(**study.provenance(),source_commit=head,kind=args.kind,passed=True,job_ids=ids,
                receipt=str(receipts[0]),receipt_sha256=digest(receipts[0]),rows=expected)
    (out/'submitted_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
