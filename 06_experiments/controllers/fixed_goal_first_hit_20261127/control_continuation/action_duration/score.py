"""Ordered first-arrival effects of one randomized action followed by exploration."""
import argparse
import json
from pathlib import Path

import numpy as np

from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash


HERE = Path(__file__).resolve().parent
DEADLINES = (1, 4, 16, 64)


def first_times(rows, winner, done, valid, episodes, goals, horizon):
    """The genuine successor of transition t has arrival time 1 for a command at t."""
    missing = horizon + 1
    times = np.full((len(rows), goals), missing, dtype=np.int16)
    live = np.arange(len(rows))
    for delay in range(1, horizon + 1):
        if not len(live):
            break
        at = rows[live] + delay - 1
        if np.any(at >= len(done)) or np.any(episodes[at] != episodes[rows[live]]) or not valid[at].all():
            raise ValueError(f"Unresolved path on a declared request at delay {delay}")
        hit = winner[at] < goals
        targets = winner[at][hit]
        observed = live[hit]
        times[observed, targets] = np.minimum(times[observed, targets], delay)
        live = live[~done[at]]
    return times


def score_order(times, current, selected, factual_action, actions, deadline):
    """Return IPW counts for each decision and goal, averaging over eligible rivals."""
    goals = times.shape[1]
    eligible = current[:, None] != np.arange(goals)
    eligible_pairs = eligible[:, :, None] & eligible[:, None, :]
    target_first = (times[:, :, None] < times[:, None, :]) & (times[:, :, None] <= deadline)
    events = eligible_pairs & target_first
    matches = selected == factual_action[:, None]
    rivals = eligible.sum(axis=1) - 1
    if np.any(rivals < 1):
        raise ValueError("At least two goals must be initially absent")
    own = actions * events.sum(axis=2) * matches / rivals[:, None]
    alternate = actions * (events & matches[:, None, :]).sum(axis=2) / rivals[:, None]
    return eligible, own, alternate


def cluster_interval(numerator, denominator, episode_index, draws):
    block_num = np.bincount(episode_index, weights=numerator)
    block_den = np.bincount(episode_index, weights=denominator)
    estimates = block_num[draws].sum(axis=1) / block_den[draws].sum(axis=1)
    return np.quantile(estimates, [.025, .975]).tolist()


def replay_panel(replay):
    """Return held-out rows, outcome windows, and bootstrap draws; keeps no raw cores."""
    replay = Path(replay)
    fit = json.loads((HERE.parent / "randomized_native/report.json").read_text())
    if (file_hash(replay / "replay.npz") != fit["replay_sha256"] or
            file_hash(replay / "metadata.json") != fit["metadata_sha256"]):
        raise ValueError("Replay or collector differs from published randomized probe")
    goals = fit["layout"]["goals"]
    actions = fit["actions"]
    with np.load(replay / "replay.npz") as data:
        episodes, done = data["episode_id"], data["physical_done"]
        if not np.array_equal(episodes[1:] != episodes[:-1], done[:-1]):
            raise ValueError("Physical terminal and trajectory boundaries differ")
        _, test = episode_split(episodes, 1 / 3, 99)
        rows = test[data["random_action"][test]]
        heldout, blocks = np.unique(episodes[rows], return_inverse=True)
        if len(rows) != fit["test_rows"] or heldout.tolist() != fit["test_episodes"]:
            raise ValueError("Original held-out episode partition differs")
        current, detail = state_codes(data["core"][rows], goals, fit["expanded"])
        dg = data["successor_dg"]
        winner = np.where(dg.max(axis=1) > 0, dg.argmax(axis=1), goals)
        factual_action = data["action"][rows]
        times = first_times(rows, winner, done, data["successor_valid"], episodes, goals, max(DEADLINES))
    rng = np.random.default_rng(311)
    draws = rng.integers(len(heldout), size=(2000, len(heldout)))
    return dict(rows=rows, current=current, detail=detail, times=times, factual_action=factual_action,
                actions=actions, heldout=heldout, blocks=blocks, draws=draws)


def summarize_actions(panel, selected, sham_selected=None):
    """Score precomputed N-decisions x G-goals action arrays on the identical panel."""
    def score(prescribed, deadline):
        prescribed = np.asarray(prescribed)
        if (prescribed.shape != panel["times"].shape or prescribed.dtype.kind not in ("u", "i") or
                np.any(prescribed < 0) or np.any(prescribed >= panel["actions"])):
            raise ValueError("Expected one valid integer action per held-out row and goal")
        return score_order(panel["times"], panel["current"], prescribed, panel["factual_action"],
                           panel["actions"], deadline)

    def contrast(diff, eligible):
        denominator = eligible.sum(axis=1)
        targets = eligible.sum(axis=0)
        blocks, draws = panel["blocks"], panel["draws"]
        return dict(difference=float(diff.sum()/denominator.sum()),
                    episode_interval=cluster_interval(diff.sum(axis=1), denominator, blocks, draws),
                    per_target_difference=(diff.sum(axis=0)/targets).tolist(),
                    per_target_episode_interval=[
                        cluster_interval(diff[:, g], eligible[:, g], blocks, draws) for g in range(len(targets))])

    results = []
    for deadline in DEADLINES:
        eligible, own, alternate = score(selected, deadline)
        targets = eligible.sum(axis=0)
        denominator = eligible.sum(axis=1)
        n = int(targets.sum())
        difference = own - alternate
        record = dict(horizon=deadline, requests=n, directed_pairs=int((denominator*(denominator-1)).sum()),
                      own_order=float(own.sum()/n), alternate_order=float(alternate.sum()/n),
                      per_target_requests=targets.tolist(), **contrast(difference, eligible))
        if deadline == 1:
            immediate = difference
        else:
            record["target_first_after_step_one"] = contrast(difference - immediate, eligible)
        if sham_selected is not None:
            _, sham_own, sham_other = score(sham_selected, deadline)
            record["difference_minus_sham_difference"] = contrast(difference - (sham_own - sham_other), eligible)
        results.append(record)
    return results


def run(replay):
    policy_dir = HERE.parent / "randomized_native"
    fit = json.loads((policy_dir / "report.json").read_text())
    metadata = json.loads((replay / "metadata.json").read_text())
    if file_hash(policy_dir / "policy.npz") != fit["policy_sha256"]:
        raise ValueError("Frozen policy differs from published randomized probe")
    panel = replay_panel(replay)
    result = dict(replay_sha256=fit["replay_sha256"], policy_sha256=fit["policy_sha256"],
                  design_sha256=file_hash(HERE / "design.md"), collector_sha256=metadata["collector_sha256"],
                  source_sha256=file_hash(__file__), episodes=panel["heldout"].tolist(),
                  randomized_decisions=len(panel["rows"]),
                  policies={})
    with np.load(policy_dir / "policy.npz") as archive:
        for name in ("one_step_action", "planned_action"):
            results = summarize_actions(panel, archive[name][panel["detail"]])
            previous = fit["models"]["winner_and_trace"][name]
            h1 = results[0]
            if not (h1["requests"] == previous["eligible_requests"] and
                    np.isclose(h1["difference"], previous["difference"]) and
                    np.isclose(h1["own_order"], previous["requested_arrival"]) and
                    np.isclose(h1["alternate_order"], previous["alternate_command_arrival"])):
                raise ValueError("One-decision estimate differs from original native probe")
            result["policies"][name] = results
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    args = parser.parse_args()
    (HERE / "results.json").write_text(json.dumps(run(args.replay), indent=2, allow_nan=False) + "\n")
