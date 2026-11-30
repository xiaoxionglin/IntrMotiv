"""Score decision-time physical footprint entry on certified, winner-stopped routes."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hpc_runs.first_hit_control.aggregate_evaluation import (
    POLICIES, contrast_summary, file_hash, iter_certified_trial_rows, validate_completed_aggregate)
from hpc_runs.first_hit_control.trace_analysis import footprint_events, load_field, trace_arrays
from hpc_runs.intrmotiv_study.spatial_contract import spatial_rate_maps


class Atlas:
    """Cache canonical XY lookups, preserving the historical atlas [x,y,identity] axes."""

    def __init__(self, field):
        self.field = field
        self.goals = field["components"].shape[2]
        self.bin_at = lru_cache(maxsize=100_000)(self._bin_at)

    def _bin_at(self, x, y):
        field = self.field
        _, visited, valid = spatial_rate_maps(np.array([[x, y, 0.]]), np.ones((1, 1)),
                                               field['bounds'], len(field['occupancy']))
        if not valid[0]:
            return -2, -2
        row, col = np.argwhere(visited)[0]
        if field['occupancy'][col, row] <= 0:
            return -1, -1
        return int(col), int(row)

    def classify(self, pose):
        bins = np.asarray([self.bin_at(x, y) for x, y in pose[:, :2]], int)
        x, y = bins.T
        known = x >= 0
        labels = np.zeros((len(pose), self.goals), dtype=int)
        labels[known] = self.field["components"][x[known], y[known]]
        support = self.field["occupancy"][x.clip(min=0), y.clip(min=0)].copy()
        support[~known] = 0
        return labels, bins, support


def pack_path(row, atlas):
    """Retain only lookup outcomes and data needed to match observed path prefixes."""
    if not row['issued']:
        return None
    pose, _, _ = trace_arrays(row, atlas.goals)
    labels, bins, support = atlas.classify(pose)
    visits = []
    for column in labels.T:
        components, times = np.unique(column, return_index=True)
        visits.append({int(c): int(t) for c, t in zip(components, times) if c > 0})
    # Cross-check the existing own-command spatial endpoint/entry scorer on each trial.
    own = row["command"]
    canonical = footprint_events(pose, own, atlas.field)
    known = bins[:, 0] >= 0
    if (canonical["half_peak_footprint_first_observed_time"] != min(visits[own].values(), default=None)
            or canonical["half_peak_footprint_initial"] != (bool(labels[0, own]) if known[0] else None)
            or canonical["half_peak_footprint_last_observed"] != (bool(labels[-1, own]) if known[-1] else None)
            or canonical["half_peak_footprint_out_of_bounds_samples"] != int((bins[:, 0] == -2).sum())
            or canonical["half_peak_footprint_unmapped_in_bounds_samples"] != int((bins[:, 0] == -1).sum())):
        raise ValueError("Physical outcomes disagree with canonical trace_analysis")
    end = len(pose) - 1
    unknown = np.flatnonzero(~known)
    return dict(xy=pose[:, :2], initial=labels[0] if known[0] else None, visits=visits,
                first=np.array([min(v.values(), default=end + 1) for v in visits]), end=end,
                unknown=int(unknown[0]) if len(unknown) else end + 1, support=support,
                unmapped=int((bins[:, 0] == -1).sum()), outside=int((bins[:, 0] == -2).sum()),
                samples=len(pose), terminal=row["physical_done"], winner=row["hit_time"],
                seed=row["prefix_seed"], elapsed=row["elapsed"])


def prefix_score(path, goal, rival, limit):
    left, right = path['first'][goal], path['first'][rival]
    if min(left, right) > limit:
        order = "neither"
    elif left == right:
        order = "tie"
    else:
        order = "target_first" if left < right else "rival_first"
    point = int(order == "target_first")
    uncertain = path["unknown"] <= limit and path["unknown"] < min(left, right)
    entry = int(left <= limit)
    entry_uncertain = not entry and path['unknown'] <= limit
    return dict(order=order, score=point, bounds=(0, 1) if uncertain else (point, point),
                entry=entry, entry_bounds=(entry, int(entry or entry_uncertain)))


def pair_score(own, other, goal, rival):
    if own is None or other is None:
        return dict(lower=-1, upper=1, mean_observed=None, entry_lower=-1, entry_upper=1,
                    entry_observed=None, missing=True, stratum="unissued")
    if (own["seed"] != other["seed"] or not np.array_equal(own["xy"][0], other["xy"][0])
            or not np.array_equal(own["initial"], other["initial"])):
        raise ValueError("Commands do not share a certified start")
    limit = min(own["end"], other["end"])
    a, b = (prefix_score(p, goal, rival, limit) for p in (own, other))
    equal = np.array_equal(own["xy"][:limit+1], other["xy"][:limit+1])
    initial = own["initial"]
    if initial is None:
        stratum = "initial_atlas_unknown"
    else:
        stratum = ("initial_neither", "initial_target", "initial_rival", "initial_both")[
            int(initial[goal] > 0) + 2 * int(initial[rival] > 0)]
    return dict(lower=0 if equal else a["bounds"][0] - b["bounds"][1],
                upper=0 if equal else a["bounds"][1] - b["bounds"][0],
                mean_observed=a["score"] - b["score"],
                entry_lower=0 if equal else a["entry_bounds"][0] - b["entry_bounds"][1],
                entry_upper=0 if equal else a["entry_bounds"][1] - b["entry_bounds"][0],
                entry_observed=a["entry"] - b["entry"], limit=limit, equal=equal,
                unequal_stop=own["end"] != other["end"], own_order=a["order"],
                competitor_order=b["order"], stratum=stratum, missing=False)


def distributions(values):
    return dict(n=len(values), mean=float(np.mean(values)) if values else None,
                median=float(np.median(values)) if values else None)


def paired_summary(rows, sources):
    report = {}
    for name, low, high, point in [('first', 'lower', 'upper', 'mean_observed'),
                                   ('target_entry', 'entry_lower', 'entry_upper', 'entry_observed')]:
        bounded = [dict(source=r["source"], lower=r[low], upper=r[high], missing=r['missing']) for r in rows]
        summary = contrast_summary(bounded, sources)
        report[name] = dict(atlas_uncertainty=summary, sampled_observed_difference=distributions(
            [r[point] for r in rows if r[point] is not None]))
    usable = [r for r in rows if not r['missing']]
    report.update(initial_strata=dict(Counter(r["stratum"] for r in rows)),
                  common_cutoff=distributions([r['limit'] for r in usable]),
                  unequal_stops=sum(r["unequal_stop"] for r in usable),
                  identical_xy_prefixes=sum(r["equal"] for r in usable),
                  own_order=dict(Counter(r["own_order"] for r in usable)),
                  competitor_order=dict(Counter(r["competitor_order"] for r in usable)))
    return report


def own_summary(paths):
    counts = Counter()
    components, latency, after_initial, supports = Counter(), [], [], []
    for p, g in paths:
        counts["declared"] += 1
        if p is None:
            counts["unissued"] += 1
            continue
        counts["issued"] += 1
        counts["unknown_terminal"] += int(p["terminal"])
        counts["unknown_pose_samples"] += p["outside"] + p["unmapped"]
        counts["out_of_bounds_samples"] += p["outside"]
        counts["in_bounds_unmapped_samples"] += p["unmapped"]
        counts["observed_pose_samples"] += p["samples"]
        counts["winner_arrivals"] += p["winner"] is not None
        counts["initial_unknown"] += p["initial"] is None
        visits = p['visits'][g]
        detected = p["winner"] is not None
        if not visits:
            counts["winner_without_observed_field" if detected else "neither_event_observed"] += 1
            counts["no_entry_with_unknown"] += p["unknown"] <= p["end"] or p["terminal"]
            continue
        t = min(visits.values())
        first_component = min(visits, key=visits.get)
        components[f"{g}:{first_component}"] += 1
        counts["observed_field_entry"] += 1
        counts["multiple_components_visited"] += len(visits) > 1
        counts["initial_inside"] += t == 0
        counts["unknown_before_observed_entry"] += p["unknown"] < t
        key = ("field_before_winner" if t < p["winner"] else "field_at_winner") if detected else "field_without_winner"
        counts[key] += 1
        latency.append(t)
        if t:
            after_initial.append(t)
        supports.append(float(p["support"][t]))
    return dict(counts=dict(counts), first_component_counts=dict(components),
                observed_entry_time=distributions(latency), positive_entry_time=distributions(after_initial),
                occupancy_at_first_observed_entry=distributions(supports))


def write_csv(path, rows):
    with gzip.open(path, "xt", newline="") as stream:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)


def path_rows(paths, goals):
    for (policy, s, rep, c), p in sorted(paths.items()):
        for g in goals:
            visits = p["visits"][g] if p else {}
            t = min(visits.values(), default=None)
            yield dict(policy=policy, source=s, repeat=rep, command=c, goal=g, issued=p is not None,
                initial_component=(int(p['initial'][g]) if p and p['initial'] is not None else None),
                first_observed_time=t, first_observed_component=min(visits,key=visits.get) if visits else None,
                atlas_occupancy_at_entry=int(p['support'][t]) if t is not None else None,
                component_first_times=json.dumps(visits, sort_keys=True),
                winner_time_for_command=p['winner'] if p else None, last_observed_time=p['end'] if p else None,
                first_unknown_pose=(p['unknown'] if p and p['unknown'] <= p['end'] else None),
                unmapped_pose_samples=p['unmapped'] if p else None, out_of_bounds_pose_samples=p['outside'] if p else None,
                unknown_terminal=p['terminal'] if p else None)


def analyze(report_path, audit_path, npz, output):
    report_path, audit_path, npz, output = map(Path, (report_path, audit_path, npz, output))
    if output.exists():
        raise FileExistsError(output)
    report, audit = (json.loads(p.read_text()) for p in (report_path, audit_path))
    ids = report['identities']
    goals = ids["goal_vocabulary"]
    targets = ids['observed_targets']
    repeats = ids['config']['repeats']
    receipts = report['input_receipts']
    sources = sorted(s for receipt in receipts for s in receipt['source_ids'])
    if report['schema'] == 'intrmotiv/partial-established-shard-description/v1':
        if (sources != report['included_sources'] or report['excluded_sources'] != sorted(set(goals)-set(sources))
                or file_hash(audit_path) != report['field_audit_sha256'] or file_hash(npz) != report['field_archive_sha256']):
            raise ValueError('Partial source panel or field provenance differs')
        scope = 'partial'
    else:
        scope = validate_completed_aggregate(report)
        if sources != goals:
            raise ValueError('Incomplete full source panel')
    if (goals != list(range(len(goals))) or len(set(sources)) != len(sources)
            or not audit['all_recorded_checks_passed']
            or ids['source_checkpoint_sha256'] != audit['artifacts']['checkpoint']['sha256']
            or ids['source_config_sha256'] != audit['artifacts']['source_config']['sha256']):
        raise ValueError("Invalid panel or independent field donor")
    hashes = {str(p.resolve()): file_hash(p) for p in (report_path, audit_path, npz)}
    atlas = Atlas(load_field(audit_path, npz, len(goals)))
    paths = {}
    for receipt in receipts:
        for row in iter_certified_trial_rows(receipt):
            if row['commanded']:
                key = tuple(row[k] for k in ('policy','source','repeat','command'))
                if key in paths:
                    raise ValueError('Duplicate certified command')
                paths[key] = pack_path(row, atlas)
    expected = {(p,s,r,c) for p in POLICIES for s in sources for r in range(repeats) for c in targets}
    if set(paths) != expected:
        raise ValueError("Incomplete declared command panel")
    occ = atlas.field['occupancy']
    observed = occ[occ > 0]
    result = dict(schema="intrmotiv/physical-crossing-comparison/v1", scope=scope,
        implementation_sha256=file_hash(__file__), included_sources=sources, goal_vocabulary=goals,
        issued_goal_panel=targets, excluded_sources=sorted(set(goals)-set(sources)), input_sha256=hashes,
        source_trial_sha256=[r['trials_sha256'] for r in receipts],
        atlas=dict(bins=int(occ.size), visited_bins=len(observed), observations=int(occ.sum()),
            occupied_bin_count_quantiles=np.quantile(observed,[0,.25,.50,.75,1]).tolist(),
            bins_with_one_observation=int((occ == 1).sum()),
            units_with_components=sum(bool((atlas.field['components'][:,:,g] > 0).any()) for g in goals)), policies={})
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)/'data'
        work.mkdir()
        write_csv(work/'path_goal_entries.csv.gz',path_rows(paths,goals))
        all_pairs = []
        for policy in POLICIES:
            own = {g:[(paths[policy,s,r,g],g) for s in sources if s != g for r in range(repeats)] for g in targets}
            initial = [(paths[policy,g,r,g],g) for g in sources if g in targets for r in range(repeats)]
            pairs = []
            for s in sources:
                for r in range(repeats):
                    for g in set(targets)-{s}:
                        for c in set(targets)-{s,g}:
                            row = pair_score(paths[policy,s,r,g],paths[policy,s,r,c],g,c)
                            pairs.append(dict(policy=policy,source=s,repeat=r,goal=g,rival=c,**row))
            all_pairs.extend(pairs)
            result['policies'][policy] = dict(
                all_nontrivial_own=own_summary([p for group in own.values() for p in group]),
                initial_winner_rows=own_summary(initial), paired=paired_summary(pairs,sources),
                neither_initially_inside=paired_summary([r for r in pairs if r["stratum"]=="initial_neither"],sources),
                per_goal={g:dict(own=own_summary(group),paired=paired_summary([r for r in pairs if r["goal"]==g],sources))
                          for g,group in own.items()})
        # Missing comparisons carry only identification bounds, leaving observed columns blank.
        keys = list(dict.fromkeys(k for row in all_pairs for k in row))
        write_csv(work/'matched_prefix_pairs.csv.gz', ({k:row.get(k) for k in keys} for row in all_pairs))
        if any(file_hash(k) != v for k,v in hashes.items()):
            raise RuntimeError('Input bytes changed during processing')
        result['output_sha256'] = {p.name:file_hash(p) for p in work.iterdir()}
        (work/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        work.rename(output)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('report', 'field-audit', 'field-npz', 'output'):
        parser.add_argument('--'+name,required=True,type=Path)
    args = parser.parse_args()
    analyze(args.report,args.field_audit,args.field_npz,args.output)
