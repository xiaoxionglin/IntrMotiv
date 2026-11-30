"""Describe the three paired, completed native source shards on November 30."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

from hpc_runs.first_hit_control import aggregate_evaluation as ag
from hpc_runs.first_hit_control import command_metrics, field_arrivals

ROOT = Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis')
STUDY = ROOT / 'first_hit_control_20261127'
AUDIT = STUDY / 'stationary_projected_r1/analysis_launch_v1/field_reuse_audit.json'
NPZ = ROOT / 'cosyne27_checkpoint_20261011/common_panel/raw/COS27_C05_TEMPORAL_TEMPORAL_S99__00_COS27_C05_TEMPORAL_TEMPORAL_S99__COS27_C05_TEMPORAL_TEMPORAL__s99__f100007936/place_fields.npz'
GOALS = list(range(16))
SOURCES = list(range(12))
REPEATS = 3
HORIZON = 256


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(folder, output, field, audit):
    shards = [ag.read_shard(STUDY / folder / f'evaluation_sources_{i:02d}') for i in range(3)]
    identity = shards[0].identity
    if any(s.identity != identity for s in shards):
        raise ValueError('Inconsistent shard identities')
    if (identity['source_checkpoint_sha256'] != audit['artifacts']['checkpoint']['sha256']
            or identity['source_config_sha256'] != audit['artifacts']['source_config']['sha256']
            or identity['goal_vocabulary'] != GOALS or identity['observed_targets'] != GOALS
            or [g for s in shards for g in s.summary['source_panel']] != SOURCES
            or identity['config']['horizon'] != HORIZON or identity['config']['repeats'] != REPEATS):
        raise ValueError('Input disagrees with declared partial panel / field map')
    rows = [r for shard in shards for r in shard.rows]
    outcomes = ag.summarize_rows(rows, goal_vocabulary=GOALS, declared_starts=[
        (s,r) for s in SOURCES for r in range(REPEATS)], observed_targets=GOALS)
    index = command_metrics.index_rows(rows, GOALS, SOURCES, REPEATS, GOALS)
    metrics = command_metrics.summarize(rows, goals=GOALS, sources=SOURCES, repeats=REPEATS,
                                        issued_targets=GOALS, horizon=HORIZON)
    per_goal, summary, counts = [], {}, Counter()
    for policy in ag.POLICIES:
        first = ag.competing_first_records(index, policy, SOURCES, GOALS, REPEATS, HORIZON)
        summary[policy] = dict(FIRST=ag.contrast_summary(first, SOURCES), outcomes=outcomes[policy])
        for g in GOALS:
            o = outcomes[policy]['per_goal'][str(g)]
            m = metrics[str(g)]
            f = ag.contrast_summary([c for c in first if c['goal']==g], SOURCES)
            lat = m['mean_restricted_arrival_time'][policy]
            delta = m['candidate_minus_source_FIRST']
            per_goal.append(dict(policy=policy, goal=g, declared=o['declared_nontrivial_own_rows'],
                issued=o['issued_nontrivial_own_rows'], missing=o['missing_nontrivial_own_rows'],
                initial=o['initially_satisfied_own_rows'], censored=o['censored_nontrivial_own_rows'],
                hits=o['successful_nontrivial_own_rows'], rate_lower=o['success_lower_bound_declared'],
                rate_upper=o['success_upper_bound_declared'], restricted_time_lower=lat['mean_lower_bound'],
                restricted_time_upper=lat['mean_upper_bound'], hit_latency_median=m['confirmed_arrival_times'][policy]['median_decisions'],
                FIRST_lower=f['mean_lower_bound'], FIRST_upper=f['mean_upper_bound'],
                FIRST_pairs=f['declared_comparisons'], candidate_minus_source_FIRST_lower=delta['mean_lower_bound'],
                candidate_minus_source_FIRST_upper=delta['mean_upper_bound']))
    n = 0
    for shard in shards:
        for row in ag.iter_certified_trial_rows(shard.receipt):
            if row['commanded']:
                n += 1
                for e in field_arrivals.classify_path(row, len(GOALS), field):
                    counts[(e['policy'], e['command'], e['goal'], e['outcome'],
                            e['field_status'] or '', e['component'] or 0)] += 1
    if n != len(ag.POLICIES)*len(SOURCES)*REPEATS*len(GOALS):
        raise ValueError('Physical path denominator mismatch')
    output.mkdir()
    write_csv(output/'per_goal.csv', per_goal)
    write_csv(output/'components.csv', [dict(policy=p, command=c, goal=g, outcome=o, field_status=f,
              component=k or None, count=count) for (p,c,g,o,f,k), count in sorted(counts.items())])
    report = dict(schema='intrmotiv/partial-established-shard-description/v1', included_sources=SOURCES,
                  excluded_sources=[12,13,14,15], declared_goal_vocabulary=GOALS, policies=summary,
                  unique_paths=n, identities=identity, input_receipts=[s.receipt for s in shards],
                  field_archive_sha256=ag.file_hash(NPZ), field_audit_sha256=ag.file_hash(AUDIT),
                  output_sha256={p.name:ag.file_hash(p) for p in output.glob('*.csv')})
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    base = Path(sys.argv[1])
    base.mkdir()
    audit=json.loads(AUDIT.read_text())
    assert audit['all_recorded_checks_passed']
    field=field_arrivals.load_field(AUDIT, NPZ, 16)
    for folder in ('main_r1','stationary_projected_r1'):
        analyze(folder,base/folder,field,audit)
