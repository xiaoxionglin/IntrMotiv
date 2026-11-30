"""Compare frozen amplitude and calibrated winner maps at identical observed native events."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from calibrate import file_hash, locate, write_csv


from hpc_runs.first_hit_control.aggregate_evaluation import (JOINT_COHORT, REUSED_COHORT,
                                                            POLICIES, validate_completed_aggregate)
from hpc_runs.first_hit_control.field_cue_lookup import read_events


def read_partial(directory):
    path = directory/'first_events.csv.gz'
    receipt_path = directory/'first_events_receipt.json'
    receipt = json.loads(receipt_path.read_text())
    report = json.loads((directory/'report.json').read_text())
    if (receipt['schema'] != 'intrmotiv/partial-first-event-export/v1'
            or report['schema'] != 'intrmotiv/partial-established-shard-description/v1'
            or receipt['sha256'] != file_hash(path) or path.stat().st_size != receipt['bytes']
            or receipt['report_sha256'] != file_hash(directory/'report.json')):
        raise ValueError('Partial native-event export disagrees with its receipt')
    return dict(path=path, sha256=receipt['sha256'], count=receipt['count'],
                report_sha256=receipt['report_sha256'], receipt_sha256=file_hash(receipt_path),
                field_sha256=report['field_archive_sha256'], sources=report['included_sources'],
                identities=report['identities'], panel='partial_established_shards')


def read_complete(directory):
    receipt_path = directory/'retrieval.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt['schema'] != 'intrmotiv/recovered-full-analysis/v1':
        raise ValueError('Expected the complete canonical result package')
    aggregate_key, fields_key, events_key = 'aggregate/aggregate.json','fields/summary.json','fields/first_events.csv.gz'
    for key in (aggregate_key,fields_key,events_key):
        path = directory/key
        binding = receipt['outputs'][key]
        if path.stat().st_size != binding['bytes'] or file_hash(path) != binding['sha256']:
            raise ValueError(f'Complete cohort artifact disagrees with its receipt: {key}')
    aggregate = json.loads((directory/aggregate_key).read_text())
    cohort = validate_completed_aggregate(aggregate)
    fields = json.loads((directory/fields_key).read_text())
    identity = aggregate['identities']
    sources = sorted(g for part in aggregate['source_partition'] for g in part)
    if (cohort != {'original':JOINT_COHORT,'stationary':REUSED_COHORT}.get(receipt['cohort'])
            or fields['cohort'] != cohort or sources != identity['goal_vocabulary']
            or fields['schema'] != 'intrmotiv/first-winner-field-arrivals/v1'):
        raise ValueError('Field summary disagrees with its completed aggregate or cohort')
    bound_inputs = fields['input_sha256']
    aggregate_hashes = [v for k,v in bound_inputs.items() if Path(k).name=='aggregate.json']
    field_hashes = [v for k,v in bound_inputs.items() if Path(k).suffix=='.npz']
    if aggregate_hashes != [receipt['outputs'][aggregate_key]['sha256']] or len(field_hashes)!=1:
        raise ValueError('Field summary does not bind its aggregate and unique field atlas')
    path = directory/events_key
    digest = hashlib.sha256()
    with gzip.open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    if not (digest.hexdigest()==fields['events_sha256']==receipt['uncompressed_events_sha256']):
        raise ValueError('Decompressed event bytes differ from the field extractor result')
    n = fields['declared_paths'] * len(identity['goal_vocabulary'])
    if n != sum(fields['path_goal_outcomes'].values()):
        raise ValueError('Field summary path/goal denominator does not match')
    return dict(path=path, sha256=receipt['outputs'][events_key]['sha256'], count=n,
                report_sha256=receipt['outputs'][fields_key]['sha256'], receipt_sha256=file_hash(receipt_path),
                field_sha256=field_hashes[0], sources=sources, identities=identity, panel=cohort)


def analyze(calibration, event_dir, output):
    native = read_complete(event_dir) if (event_dir/'retrieval.json').is_file() else read_partial(event_dir)
    identity = native['identities']
    summary = json.loads((calibration/'summary.json').read_text())
    atlas_file = calibration/'winner_atlas.npz'
    parity_path = calibration/'parity.json'
    if file_hash(atlas_file) != summary['atlas_sha256'] or file_hash(parity_path) != summary['parity_sha256']:
        raise ValueError('Unbound winner atlas or replay parity summary')
    inputs = json.loads(parity_path.read_text())['inputs']
    if (inputs['checkpoint'] != identity['source_checkpoint_sha256']
            or inputs['source_config'] != identity['source_config_sha256']
            or inputs['common_panel_fields'] != native['field_sha256']):
        raise ValueError('Native controller and calibration donor, config or reference field differ')
    with np.load(atlas_file,allow_pickle=False) as archive:
        atlas = {key:archive['full_'+key] for key in ('occupancy','components','eligible')}
    statuses = defaultdict(Counter)
    components = Counter()
    transitions = Counter()
    all_outcomes = Counter()
    events = read_events(native['path'])
    goals = identity['goal_vocabulary']
    if list(range(atlas['components'].shape[-1])) != goals:
        raise ValueError('Native and winner-atlas goal vocabularies differ')
    expected = product(POLICIES,native['sources'],range(identity['config']['repeats']),identity['observed_targets'],goals)
    expected_count = (len(POLICIES) * len(native['sources']) * identity['config']['repeats']
                      * len(identity['observed_targets']) * len(goals))
    if native['count'] != expected_count or len(events) != expected_count or not all(key in events for key in expected):
        raise ValueError('Unexpected or incomplete native path/goal panel')
    policies = sorted(POLICIES)
    for (policy, _, _, command, goal), r in events.items():
        all_outcomes[policy,r['outcome']] += 1
        if r['outcome'] not in ('hit','initial'):
            continue
        xyz = np.array([float(r[k]) for k in ('x','y','heading')])
        new_status, component = locate(xyz,goal,atlas)
        if r['outcome']=='initial':
            category='initial'
        else:
            category='requested_noninitial' if command==goal else 'incidental_noninitial'
        key = policy,goal,category
        old_status = r['field_status']
        transitions[key+(old_status,new_status)] += 1
        if component is not None:
            components[key+(component,)] += 1
        counts = statuses[key]
        counts['events'] += 1
        counts['frozen_amplitude_mapped'] += int(old_status=='mapped_component')
        counts[new_status] += 1
    output.mkdir()
    names = ('events','frozen_amplitude_mapped','mapped_component','outside_half_peak','ineligible_goal','unmapped_bin','out_of_bounds')
    metrics = []
    for policy in sorted(policies):
        for goal in range(atlas['components'].shape[-1]):
            for category in ('requested_noninitial','incidental_noninitial','initial'):
                counts = statuses[policy,goal,category]
                metrics.append(dict(policy=policy,goal=goal,category=category,**{k:counts[k] for k in names}))
    write_csv(output/'per_goal.csv',metrics)
    cols=('policy','goal','category','old_status','new_status')
    if transitions:
        write_csv(output/'label_changes.csv',[dict(zip(cols,k),count=v) for k,v in sorted(transitions.items())])
    else:
        (output/'label_changes.csv').write_text(','.join((*cols,'count'))+'\n')
    if components:
        write_csv(output/'winner_components.csv',[dict(zip(('policy','goal','category','component'),k),count=v)
                                                  for k,v in sorted(components.items())])
    totals = [dict(policy=p,category=c,**{k:sum(r[k] for r in metrics if r['policy']==p and r['category']==c)
                                          for k in names})
              for p in sorted(policies) for c in ('requested_noninitial','incidental_noninitial','initial')]
    report = dict(schema='intrmotiv/reclassify-native-first-winner-events/v1',event_sha256=native['sha256'],
                  native_report_sha256=native['report_sha256'],native_receipt_sha256=native['receipt_sha256'],
                  panel=native['panel'],calibration_sha256=file_hash(calibration/'summary.json'),
                  atlas_sha256=summary['atlas_sha256'],script_sha256=file_hash(__file__),sources=sorted(native['sources']),
                  path_goal_outcomes=[dict(policy=p,outcome=o,count=n) for (p,o),n in sorted(all_outcomes.items())],
                  totals=totals,scope='First observed goal-specific event on each saved command-stopped path. '
                  'Requested, incidental and time-zero outcomes are kept distinct.')
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('calibration','event_dir','output'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    analyze(args.calibration,args.event_dir,args.output)
