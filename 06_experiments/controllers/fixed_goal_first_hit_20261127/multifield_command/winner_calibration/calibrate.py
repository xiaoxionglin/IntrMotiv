"""Independent winner maps, full-episode cross-fitting and predecessor recognition."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from hpc_runs.first_hit_control.collector import file_hash
from hpc_runs.first_hit_control.detectors import detector_hits
from hpc_runs.intrmotiv_study import spatial_contract as spatial


def entry_events(winners, episodes):
    """Return (time, goal, previous distinct goal) after resetting at boundaries."""
    events = []
    previous = None
    for index, row in enumerate(winners):
        if index == 0 or episodes[index] != episodes[index-1]:
            previous = None
        active = np.flatnonzero(row)
        if len(active) > 1:
            raise ValueError('Winner detector yielded multiple winners')
        if active.size:
            goal = int(active[0])
            if goal != previous:
                events.append((index, goal, previous))
                previous = goal
    return events


def make_atlas(pose, wins):
    fields = spatial.calculate_place_field_details(pose, wins, spatial.SpatialBounds(), 19, (0.5,))
    return dict(occupancy=fields['occupancy'].T, components=fields['field_component_labels'][0].swapaxes(0, 1),
                rate=fields['rate_maps'].swapaxes(0, 1), smoothed_rate=fields['smoothed_rate_maps'].swapaxes(0, 1),
                eligible=fields['field_eligible'], counts=fields['field_active_observation_count'],
                active_bins=fields['field_active_bin_count'], ncomponents=fields['field_component_count'][0])


def locate(xyz, g, atlas):
    """Respect occupancy first; distinguish ineligible DG from mapped subthreshold bins."""
    grain = atlas['occupancy'].shape[0]
    _, occupancy, valid = spatial.spatial_rate_maps(np.asarray(xyz).reshape(1, 3), np.ones((1, 1)),
                                                   spatial.SpatialBounds(), grain)
    if not valid[0]:
        return 'out_of_bounds', None
    y, x = np.argwhere(occupancy)[0]
    if not atlas['occupancy'][x, y]:
        return 'unmapped_bin', None
    if not atlas['eligible'][g]:
        return 'ineligible_goal', None
    label = int(atlas['components'][x, y, g])
    return ('mapped_component', label) if label else ('outside_half_peak', None)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mode(counts):
    return min(counts, key=lambda label:(-counts[label], label))


def recognition(entries, pose, even, atlas, n_goals):
    goal_counts = defaultdict(Counter)
    cue_counts = defaultdict(Counter)
    exclusions = dict(train=Counter(), test=Counter())
    for t, g, h in entries:
        if not even[t]:
            continue
        status, c = locate(pose[t], g, atlas)
        exclusions['train'][status] += 1
        if c is not None:
            goal_counts[g][c] += 1
            cue_counts[g, h][c] += 1
    by_goal = [Counter() for _ in range(n_goals)]
    pairs = defaultdict(Counter)
    trial_counts = defaultdict(Counter)
    for t, g, h in entries:
        if even[t]:
            continue
        counts = by_goal[g]
        counts['all_odd_entries'] += 1
        status, c = locate(pose[t], g, atlas)
        exclusions['test'][status] += 1
        if c is None:
            continue
        counts['mapped_test_entries'] += 1
        if not goal_counts[g]:
            counts['goal_without_training_labels'] += 1
            continue
        baseline = mode(goal_counts[g])
        pair = cue_counts.get((g,h), {})
        cue = mode(pair) if pair else baseline
        counts['evaluable'] += 1
        counts['goal_correct'] += int(baseline == c)
        counts['cue_correct'] += int(cue == c)
        counts['cue_helps'] += int(cue == c and baseline != c)
        counts['cue_hurts'] += int(cue != c and baseline == c)
        counts['missing_predecessor'] += int(h is None)
        counts['unseen_cue_pair'] += int(not pair)
        counts['single_entry_training_cue_pair'] += int(sum(pair.values()) == 1)
        counts['unseen_goal_component'] += int(c not in goal_counts[g])
        pairs[g, h][c] += 1
        trial_counts[g,h]['goal_correct'] += int(baseline == c)
        trial_counts[g,h]['cue_correct'] += int(cue == c)
    pair_rows = []
    for g,h in sorted(set(cue_counts)|set(pairs), key=lambda key:(key[0],-1 if key[1] is None else key[1])):
        train = cue_counts.get((g,h), {})
        test = pairs.get((g,h), {})
        pair_rows.append(dict(goal=g, predecessor=h, train=sum(train.values()), test=sum(test.values()),
                              train_by_component=json.dumps(train,sort_keys=True),
                              test_by_component=json.dumps(test,sort_keys=True),
                              goal_prediction=mode(goal_counts[g]),cue_prediction=mode(train) if train else mode(goal_counts[g]),
                              goal_correct=trial_counts[g,h]['goal_correct'],cue_correct=trial_counts[g,h]['cue_correct']))
    names = ('all_odd_entries','mapped_test_entries','goal_without_training_labels','evaluable','goal_correct',
             'cue_correct','cue_helps','cue_hurts','missing_predecessor','unseen_cue_pair',
             'single_entry_training_cue_pair','unseen_goal_component')
    rows = [dict(goal=g, **{name:counts[name] for name in names}) for g,counts in enumerate(by_goal)]
    report = dict(coverage=exclusions, counts={name:sum(row[name] for row in rows) for name in names})
    return rows, pair_rows, report


def analyze(result, output):
    parity_path, series = result/'parity.json', result/'series.npz'
    parity = json.loads(parity_path.read_text())
    if not(parity['all_pass'] and parity['post_input_hashes_equal'] and parity['actor_before']==parity['actor_after']
           and parity['graph_before']==parity['graph_after'] and parity['series_sha256']==file_hash(series)):
        raise ValueError('Frozen reference replay parity required')
    with np.load(series, allow_pickle=False) as archive:
        pose, dg, episodes = (archive[k] for k in ('pose','dg','episode'))
    if dg.shape!=(10001,16) or pose.shape!=(10001,3) or episodes.shape!=(10001,) or not np.isfinite(dg).all():
        raise ValueError('Unexpected panel shape or invalid DG')
    if np.any(np.diff(episodes)<0) or not np.array_equal(np.unique(episodes),np.arange(episodes[-1]+1)):
        raise ValueError('Episode order changed')
    wins = detector_hits(torch.from_numpy(dg), 'winner').numpy()
    entries = entry_events(wins, episodes)
    even = episodes % 2 == 0
    masks = dict(full=np.ones(len(episodes), dtype=bool),even=even,odd=~even)
    atlas = {name:make_atlas(pose[mask], wins[mask]) for name,mask in masks.items()}
    output.mkdir()
    atlas_path = output/'winner_atlas.npz'
    np.savez_compressed(atlas_path, **{name+'_'+key:value for name,values in atlas.items() for key,value in values.items()})
    entry_counts = defaultdict(Counter)
    for t, g, _ in entries:
        train = 'odd' if even[t] else 'even'
        status, _ = locate(pose[t], g, atlas[train])
        entry_counts[train, g][status] += 1
    common = (atlas['even']['occupancy']>0)&(atlas['odd']['occupancy']>0)
    rows = []
    statuses = ('out_of_bounds','unmapped_bin','ineligible_goal','outside_half_peak','mapped_component')
    for g in range(dg.shape[1]):
        row = dict(goal=g)
        for name, use in atlas.items():
            for key in ('counts','active_bins','eligible','ncomponents'):
                row[name+'_'+key] = int(use[key][g])
        first = (atlas['even']['components'][:,:,g]>0) & common
        second = (atlas['odd']['components'][:,:,g]>0) & common
        union = int((first|second).sum())
        overlap = int((first&second).sum())
        row.update(shared_occupied_bins=int(common.sum()), mask_overlap=overlap, mask_union=union,
                   mask_jaccard=overlap/union if union and row['even_eligible'] and row['odd_eligible'] else None)
        for train in ('even','odd'):
            # 'even_map' classifies entries from held-out odd episodes, and vice versa.
            observed = entry_counts[train,g]
            for status in statuses:
                row[train+'_map_'+status] = observed[status]
            row[train+'_map_entries'] = sum(observed.values())
        rows.append(row)
    write_csv(output/'per_goal.csv',rows)
    episode_counts = []
    all_epochs = np.unique(episodes)
    for e in all_epochs:
        mask = episodes==e
        episode_counts.append(dict(episode=int(e), observations=int(mask.sum()), positives=int(wins[mask].sum()),
                                   distinct_entries=sum(1 for t,_,_ in entries if episodes[t]==e)))
    write_csv(output/'per_episode.csv',episode_counts)
    recog = dict(skipped='fewer than four episodes')
    if len(all_epochs)>=4:
        goal_rows, pair_rows, recog = recognition(entries,pose,even,atlas['even'],dg.shape[1])
        write_csv(output/'recognition_per_goal.csv',goal_rows)
        if pair_rows:
            write_csv(output/'recognition_per_pair.csv',pair_rows)
    summary = dict(schema='intrmotiv/independent-winner-calibration/v1',parity_sha256=file_hash(parity_path),
                   series_sha256=file_hash(series),atlas_sha256=file_hash(atlas_path),
                   protocol_sha256=file_hash(Path(__file__).parent/'protocol.md'),code_sha256=file_hash(__file__),
                   spatial_source_sha256=file_hash(spatial.__file__),recognition=recog,n_episodes=len(all_epochs),
                   n_observations=len(episodes),n_positive_observations=int(wins.sum()),n_entries=len(entries),
                   vocabulary_size=dg.shape[1],
                   visited_bins={name:int((a['occupancy']>0).sum()) for name,a in atlas.items()})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay_result',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    analyze(args.replay_result,args.output)
