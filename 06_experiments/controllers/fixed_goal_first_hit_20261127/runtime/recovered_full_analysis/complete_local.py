"""Finish portable analyses of verified full native cohorts on the desktop."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
REPO = STUDY.parents[2]
FIELDS = STUDY / 'multifield_command'
CALIBRATION = FIELDS / 'winner_calibration'
DISPATCH = STUDY / 'option_dispatch'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CALIBRATION))
sys.path.insert(0, str(FIELDS/'figures'))

from rescore_native import analyze as rescore_winners, read_complete
from plot_landmark_control import render as render_landmark_plot
from hpc_runs.first_hit_control import field_cue_lookup as cue, field_option_oracle, option_dispatch as dispatch
from hpc_runs.first_hit_control import option_repertoire, route_choice


BOTH = ('original', 'stationary')
GOALS = list(range(16))
RESERVED = list(range(12,16))
RESULTS = {name: HERE.parent/f'full_{name}_results' for name in BOTH}
LOOKUP = FIELDS/'native_lookup.json'
WINNER_ATLAS = CALIBRATION/'results_8963484'
FROZEN = DISPATCH/'frozen.json'
SCORERS = Path(dispatch.__file__).parent


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write('\n')


def verified_cohort(cohort, launch=HERE):
    root = RESULTS[cohort]
    native = read_complete(root)
    receipt = read(root/'retrieval.json')
    job = next(j for j in read(launch/'submission.json')['jobs'] if j['cohort']==cohort)
    accounting = (root/'accounting.txt').read_text().splitlines()
    if (receipt['cohort'] != cohort or receipt['job_id'] != job['job_id']
            or not any(row.split('|')[:3]==[job['job_id'],'COMPLETED','0:0'] for row in accounting)
            or receipt['source_manifest_sha256'] != cue.digest(launch/'source.sha256')):
        raise ValueError('Retrieved outputs do not bind their completed reviewed job')
    identity = native['identities']
    if (native['sources'] != GOALS or identity['goal_vocabulary'] != GOALS
            or identity['observed_targets'] != GOALS or identity['config']['repeats'] != 3
            or identity['config']['horizon'] != 256 or native['count'] != 2*16*3*16*16
            or read(LOOKUP)['field_sha256'] != native['field_sha256']):
        raise ValueError('Unexpected full panel or field atlas')
    partial = FIELDS/('partial_main_r1.json' if cohort=='original' else 'partial_stationary_projected_r1.json')
    if cue.digest(LOOKUP) != read(partial)['lookup_sha256']:
        raise ValueError('Atlas option assignments differ from their frozen partial-panel version')
    aggregate = read(root/'aggregate/aggregate.json')
    union_path = root/'recovered_source_summary.json'
    recovered = [r for r in aggregate['input_receipts'] if r['source_ids']==RESERVED]
    recovered_name = read(launch/'environment.json').get('recovered_source_shard','evaluation_sources_03_union_v1')
    if (len(recovered)!=1 or Path(recovered[0]['directory']).name != recovered_name
            or receipt['input_summaries'].get(recovered[0]['directory']) != recovered[0]['summary_sha256']
            or cue.digest(union_path) != recovered[0]['summary_sha256']):
        raise ValueError('Reserved start summary does not match the aggregate and retrieval receipts')
    return native


def seed_map(signatures, library):
    seeds = {(r['source'],r['repeat']): r['seed'] for r in signatures}
    expected = set(library.starts)
    if (len(seeds)!=len(signatures) or not set(seeds)<=expected
            or any(k not in seeds and (library.outcomes[i]!='unissued').any()
                   for i,k in enumerate(library.starts))):
        raise ValueError('Invalid or missing reserved discovery seed for an issued history')
    return seeds


def frozen_lookup(native, library, seeds, output):
    table = read(FROZEN)
    partial_path = DISPATCH/'partial.json'
    frozen_hash = cue.digest(FROZEN)
    if (frozen_hash != read(partial_path)['frozen_sha256']
            or table['schema'] != 'intrmotiv/frozen-option-dispatch/v1'
            or table['design_sha256'] != dispatch.DESIGN_SHA
            or cue.digest(DISPATCH/'design.md') != dispatch.DESIGN_SHA
            or table['implementation_sha256'] != cue.digest(dispatch.__file__)
            or table['grid_sha256'] != cue.digest(DISPATCH/'grid.json')
            or table['calibration_events_sha256'] != read(partial_path)['stationary_events_sha256']
            or table['assessment_sources'] != RESERVED or table['training_sources']!=list(range(12))
            or table['field_archive_sha256']!=native['field_sha256']
            or table['donor_sha256']!=native['identities']['source_checkpoint_sha256']
            or table['fitted_sha256']!=native['identities']['fitted_checkpoint_sha256']):
        raise ValueError('Frozen prospectively declared source, fit, design or assignment differs')
    bounds = dispatch.order_bounds(library)
    def scored(assignment):
        return dispatch.score(library,{i:assignment for i in range(len(library.starts))},bounds)
    root = RESULTS['stationary']
    receipt = read(root/'retrieval.json')
    write(output, dict(schema='intrmotiv/prospective-option-dispatch/v1',
        aggregate_sha256=receipt['outputs']['aggregate/aggregate.json']['sha256'],
        events_sha256=receipt['uncompressed_events_sha256'], compressed_events_sha256=native['sha256'],
        frozen_sha256=frozen_hash, recovered_summary_sha256=cue.digest(root/'recovered_source_summary.json'),
        sources=RESERVED, assessment_seeds=sorted(set(seeds.values())),
        shared_training_seeds=sorted(set(seeds.values()).intersection(table['training_seeds'])),
        direct=scored(GOALS), calibrated=scored(table['table'])))


def unresolved(library):
    return dict(Counter(str(value) for value in library.outcomes.flat if value in dispatch.UNKNOWN))


def score_cohort(cohort, native, work):
    root, events_path = RESULTS[cohort], native['path']
    events = cue.read_events(events_path)
    # The winner rescorer also certifies every expected start/option/goal tuple.
    rescore_winners(WINNER_ATLAS, root, work/'winner_calibration')
    lookup = read(LOOKUP)
    write(work/'field_lookup.json',dict(lookup_sha256=cue.digest(LOOKUP),events_sha256=native['sha256'],
        sources=GOALS, unidentified_sources=[], implementation_sha256=cue.digest(cue.__file__),
        results=cue.evaluate(lookup, events, GOALS)))
    field_option_oracle.evaluate(LOOKUP,events_path,GOALS,work/'field_oracle')
    ceilings = {}
    for policy in ('source','first_hit'):
        library = dispatch.native_library(events,policy,GOALS)
        unknown = unresolved(library)
        ceilings[policy] = (dict(status='unidentified_on_declared_panel',unresolved_path_goal_events=unknown)
                            if unknown else option_repertoire.assess(library))
    write(work/'repertoire.json',dict(schema='intrmotiv/one-option-steering-ceilings/v1',
        events_sha256=native['sha256'],sources=GOALS,policies=ceilings))
    if cohort == 'stationary':
        library = dispatch.native_library(events,'first_hit',RESERVED)
        seeds = seed_map(read(root/'recovered_source_summary.json')['matched_start_signatures'],library)
        frozen_lookup(native,library,seeds,work/'reserved_frozen_lookup.json')
        output = work/'reserved_source_conditioned.json'
        unknown = unresolved(library)
        if unknown or len(set(seeds.values()))<2:
            write(output,dict(status='unidentified_on_declared_panel',sources=RESERVED,
                discovery_seeds=sorted(set(seeds.values())),unresolved_path_goal_events=unknown,
                reason='The prespecified scorer needs known endpoints and at least two discovery seeds.'))
        else:
            subprocess.run([sys.executable,'-m','hpc_runs.first_hit_control.source_conditioned_option',
                'reserved',output,'--events',events_path,'--union-summary',root/'recovered_source_summary.json',
                '--retrieval',root/'retrieval.json'],check=True,cwd=REPO)


def shared(work):
    originals, stationary = (RESULTS[c]/'fields/first_events.csv.gz' for c in BOTH)
    routes = route_choice.analyze(originals,stationary)
    if routes['inputs'] != {'original':cue.digest(originals),'stationary':cue.digest(stationary)}:
        raise ValueError('Route-choice report must distinguish both native event tables')
    write(work/'route_choice.json',routes)
    # plot_landmark_control validates equal frozen baselines and aggregate identities.
    render_landmark_plot(*(RESULTS[c]/'aggregate/aggregate.json' for c in BOTH),work/'landmark_control')


def stage_inputs(stage, launch=HERE):
    cohorts = BOTH if stage=='shared' else (stage,)
    paths = [Path(__file__),launch/'source.sha256',launch/'submission.json',launch/'environment.json']
    for cohort in cohorts:
        root = RESULTS[cohort]
        paths.extend(root/filename for filename in ('retrieval.json','accounting.txt',
            'aggregate/aggregate.json','fields/first_events.csv.gz','fields/summary.json','recovered_source_summary.json'))
    if stage=='shared':
        paths += [Path(route_choice.__file__),FIELDS/'figures/plot_landmark_control.py',SCORERS/'plot_evaluation.py']
    else:
        paths += [LOOKUP, WINNER_ATLAS/'summary.json', WINNER_ATLAS/'parity.json', WINNER_ATLAS/'winner_atlas.npz',
                  CALIBRATION/'rescore_native.py',CALIBRATION/'calibrate.py',Path(option_repertoire.__file__),
                  Path(field_option_oracle.__file__),Path(dispatch.__file__)]
    if stage!='shared':
        paths.append(FIELDS/('partial_main_r1.json' if stage=='original' else 'partial_stationary_projected_r1.json'))
    if stage=='stationary':
        paths += [FROZEN, DISPATCH/'partial.json', DISPATCH/'design.md', DISPATCH/'grid.json',
                  DISPATCH/'source_conditioned_design.md', SCORERS/'source_conditioned_option.py']
    paths += [SCORERS/'aggregate_evaluation.py', Path(cue.__file__)]
    return {str(p.relative_to(REPO)):cue.digest(p) for p in paths}


def output_hashes(directory):
    return {str(p.relative_to(directory)):cue.digest(p) for p in sorted(directory.rglob('*'))
            if p.is_file() and p!=directory/'completion.json'}


def publish(destination, inputs, run):
    if destination.exists():
        receipt = read(destination/'completion.json')
        if receipt['input_sha256']!=inputs or receipt['output_sha256']!=output_hashes(destination):
            raise ValueError(f'Existing derived cohort changed: {destination}')
        return 'verified_existing'
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp)/'results'
        work.mkdir()
        run(work)
        write(work/'completion.json',dict(schema='intrmotiv/full-local-followups/v1',
            input_sha256=inputs,output_sha256=output_hashes(work)))
        try:
            work.rename(destination)
        except OSError:
            if not destination.exists():
                raise
            # A concurrent invocation may have published its own complete cohort.
            return publish(destination,inputs,run)
    return 'published'


ACTIONS = {'original':['winner_calibration','fixed_field_lookup','field_option_oracle','option_repertoire'],
           'stationary':['winner_calibration','fixed_field_lookup','field_option_oracle','option_repertoire',
                         'reserved_source_conditioned','prospective_frozen_lookup'],
           'shared':['route_choice','16_landmark_plot']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',default='all',choices=['all',*ACTIONS])
    parser.add_argument('--output',type=Path,default=HERE.parent/'full_local_followups')
    parser.add_argument('--print-only',action='store_true')
    parser.add_argument('--launch-dir',type=Path,default=HERE,help='Reviewed analysis release containing its submission and source manifest')
    args = parser.parse_args()
    launch = args.launch_dir.resolve()
    stages = list(ACTIONS) if args.stage=='all' else [args.stage]
    for stage in stages:
        destination = args.output/stage
        cohorts = BOTH if stage=='shared' else (stage,)
        if args.print_only:
            print(json.dumps(dict(stage=stage,inputs=[str(RESULTS[c]) for c in cohorts],
                                  actions=ACTIONS[stage],output=str(destination))))
            continue
        natives = {c:verified_cohort(c,launch) for c in cohorts}
        inputs = stage_inputs(stage,launch)
        def run(work):
            if stage=='shared':
                shared(work)
            else:
                score_cohort(stage,natives[stage],work)
            if stage_inputs(stage,launch)!=inputs:
                raise RuntimeError('Inputs changed during local analysis')
        print(stage, publish(destination,inputs,run),destination,flush=True)


if __name__=='__main__':
    main()
