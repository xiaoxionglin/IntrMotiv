"""Fit action consequences on randomized overrides and test held-out one-step steering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .replay_fit import episode_split, validate_replay
from .support_analysis import certified_layout, file_hash


def state_codes(core, goals, expanded):
    """Encode the current winner and closest distinct trace-slot winner. Silence is G."""
    current = np.empty(len(core), dtype=np.int64)
    detail = np.empty_like(current)
    for start in range(0, len(core), 2048):
        subset = slice(start, start + 2048)
        trace = core[subset, : goals * expanded].reshape(-1, goals, expanded)
        codes = np.where(trace.max(axis=1) > 0, trace.argmax(axis=1), goals)
        winner = codes[:, 0]
        different = (codes != winner[:, None]) & (codes < goals)
        context = np.where(different.any(axis=1), codes[np.arange(len(codes)), different.argmax(axis=1)], goals)
        current[subset] = winner
        detail[subset] = winner * (goals + 1) + context
    return current, detail


def model_tables(current, detail, action, following, successor, done, goals, actions, *, history, sham):
    """Use an action-complete stratum, falling back to winner, then all training rows."""
    size = (goals + 1) ** 2
    offset = size + goals + 1
    code = detail if history else current
    if sham:
        rng = np.random.default_rng(9841)
        action = action.copy()
        for group in np.unique(code):
            rows = np.flatnonzero(code == group)
            action[rows] = rng.permutation(action[rows])
    groups = np.concatenate((detail, size + current, np.full(len(detail), offset)))
    repeated_action = np.tile(action, 3)
    counts = np.zeros((offset + 1, actions), dtype=int)
    np.add.at(counts, (groups, repeated_action), 1)
    if np.any(counts[offset] == 0):
        raise ValueError("Missing randomized action even in the global training table")
    states = np.arange(size)
    coarse = size + states // (goals + 1)
    chosen = np.where(counts[coarse].min(axis=1) > 0, coarse, offset)
    if history:
        chosen = np.where(counts[states].min(axis=1) > 0, states, chosen)
    denominator = counts[chosen, :, None]
    events = np.zeros((offset + 1, actions, goals + 1), dtype=int)
    np.add.at(events, (groups, repeated_action, np.tile(following, 3)), 1)
    event_p = events[chosen] / denominator
    pooled = events[chosen].sum(axis=1) / denominator.sum(axis=1)
    live = np.tile(~done, 3)
    matrix = csr_matrix((np.ones(live.sum()), (groups[live] * actions + repeated_action[live],
                        np.tile(successor, 3)[live])), shape=((offset + 1) * actions, size))
    locations = (chosen[:, None] * actions + np.arange(actions)).ravel()
    matrix = matrix[locations].multiply(1 / denominator.reshape(-1, 1)).tocsr()
    values = np.zeros((size, goals))
    nonhit = states[:, None] // (goals + 1) != np.arange(goals)
    for iteration in range(1, 3001):
        # Initial entry to g is counted in event_p. Suppress continuation after that hit.
        future = (matrix @ (values * nonhit)).reshape(size, actions, goals)
        q = event_p[:, :, :goals] + .99 * future
        update = q.max(axis=1)
        if np.max(np.abs(update - values)) < 1e-10:
            break
        values = update
    else:
        raise RuntimeError("Empirical discounted planning did not converge")
    return dict(one_step_action=event_p[:, :, :goals].argmax(axis=1), planned_action=q.argmax(axis=1),
                conditional=event_p, pooled=pooled, stratum=chosen, iterations=iteration)


def score(model, policy, current, detail, action, following, episode, goals, actions):
    """Estimate requested-minus-alternate arrival from held-out uniform random actions."""
    pi = model[policy][detail]
    eligible = current[:, None] != np.arange(goals)
    match = (pi == action[:, None]) & eligible
    alternatives = eligible.sum(axis=1) - 1
    if np.any(alternatives < 1):
        raise ValueError("Each test state requires at least two initially absent targets")
    other = (match.sum(axis=1, keepdims=True) - match) / alternatives[:, None]
    event = following[:, None] == np.arange(goals)
    own = match * event * actions
    swapped = other * event * actions * eligible
    delta = own - swapped
    attempts = eligible.sum(axis=0)
    def ratio(numerator, denominator):
        return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator != 0)
    # A state independent of its command has zero difference on each individual test row.
    episodes, index = np.unique(episode, return_inverse=True)
    blocks = np.zeros((len(episodes), 2))
    np.add.at(blocks[:, 0], index, delta.sum(axis=1))
    np.add.at(blocks[:, 1], index, eligible.sum(axis=1))
    rng = np.random.default_rng(311)
    boot = blocks[rng.integers(len(blocks), size=(2000, len(blocks)))].sum(axis=1)
    empirical = np.eye(goals + 1)[following]
    brier = lambda p: float(np.square(p - empirical).sum(axis=1).mean())
    # Counts over all unordered eligible command pairs, including states with identical choices.
    sizes = np.stack([((pi == a) & eligible).sum(axis=1) for a in range(actions)], axis=1)
    totals = eligible.sum(axis=1)
    fraction_same = ((sizes * (sizes - 1)).sum() / (totals * (totals - 1)).sum())
    return dict(randomized_decisions=len(action), heldout_episodes=len(episodes),
                eligible_requests=int(attempts.sum()), per_goal_denominators=attempts.tolist(),
                observed_next_winner_count=(event & eligible).sum(axis=0).tolist(),
                executed_action_matches_request=match.sum(axis=0).tolist(),
                requested_arrival=float(own.sum() / attempts.sum()),
                alternate_command_arrival=float(swapped.sum() / attempts.sum()),
                difference=float(delta.sum() / attempts.sum()),
                bootstrap_interval=np.quantile(boot[:, 0] / boot[:, 1], [.025, .975]).tolist(),
                per_goal_difference=[float(v) if np.isfinite(v) else None for v in ratio(delta.sum(axis=0), attempts)],
                command_pair_action_disagreement=float(1 - fraction_same),
                brier_action=brier(model["conditional"][detail, action]), brier_state=brier(model["pooled"][detail]),
                fallback_rows=dict(detail=int((model["stratum"][detail] < (goals + 1) ** 2).sum()),
                                   global_rows=int((model["stratum"][detail] == (goals + 1) ** 2 + goals + 1).sum())))


def run(replay, output):
    if output.exists():
        raise FileExistsError(output)
    meta_file, raw = replay / "metadata.json", replay / "replay.npz"
    meta = json.loads(meta_file.read_text())
    if file_hash(raw) != meta["dataset_sha256"]:
        raise ValueError("Replay hash differs from the collector certificate")
    layout, expanded, actions = certified_layout(meta)
    with np.load(raw, allow_pickle=False) as archive:
        fields = ("core", "action", "successor_core", "successor_dg", "physical_done",
                  "successor_valid", "successor_core_valid", "episode_id", "random_action")
        data = {key: archive[key] for key in fields}
    n = validate_replay(data, layout, actions)
    flag = data["random_action"]
    if (flag.shape != (n,) or flag.dtype != np.bool_ or not 0 < meta["random_action_probability"] <= 1
            or flag.sum() != meta["random_actions"]):
        raise ValueError("Randomized-action certificate is inconsistent")
    if not data["successor_valid"][flag].all() or not data["successor_core_valid"][flag].all():
        raise ValueError("Unidentified randomized successor; complete-case scores would be biased")
    goals = layout.goals
    train_rows, test_rows = episode_split(data["episode_id"], 1 / 3, 99)
    train, test = (rows[flag[rows]] for rows in (train_rows, test_rows))
    if len(test) == 0 or len(train) == 0:
        raise ValueError("Both episode partitions require randomized decisions")
    current, detail = state_codes(data.pop("core"), goals, expanded)
    following, successor = state_codes(data.pop("successor_core"), goals, expanded)
    dg = data["successor_dg"]
    if np.any(following[flag] != np.where(dg.max(axis=1) > 0, dg.argmax(axis=1), goals)[flag]):
        raise ValueError("Successor state winner and certified arrival detector disagree")
    action, done, episode = (data[k] for k in ("action", "physical_done", "episode_id"))
    report = dict(schema="intrmotiv/randomized-action-probe/v1", replay_sha256=meta["dataset_sha256"],
                  metadata_sha256=file_hash(meta_file), source_sha256=file_hash(__file__),
                  checkpoint_sha256=meta["checkpoint_sha256"], layout=meta["layout"], expanded=expanded,
                  actions=actions, training_rows=len(train), test_rows=len(test),
                  training_episodes=np.unique(episode[train]).tolist(), test_episodes=np.unique(episode[test]).tolist(),
                  training_action_counts=np.bincount(action[train], minlength=actions).tolist(),
                  test_action_counts=np.bincount(action[test], minlength=actions).tolist(), models={})
    selected = None
    for history, name in ((False, "winner"), (True, "winner_and_trace")):
        for sham in (False, True):
            model = model_tables(current[train], detail[train], action[train], following[train], successor[train],
                                 done[train], goals, actions, history=history, sham=sham)
            report["models"][name + ("_sham" if sham else "")] = {
                policy: score(model, policy, current[test], detail[test], action[test], following[test], episode[test],
                              goals, actions) for policy in ("one_step_action", "planned_action")}
            if history and not sham:
                selected = model
    output.mkdir(parents=True)
    artifact = output / "policy.npz"
    np.savez_compressed(artifact, **{k: selected[k] for k in ("one_step_action", "planned_action")})
    report["policy_sha256"] = file_hash(artifact)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.replay, args.output)
