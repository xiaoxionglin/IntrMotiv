"""Reward-free learned-graph tests of bounded contingent goal planning."""
import argparse
from collections import Counter
import json

import numpy as np

from contingent_goal import ContingentGoal


def diagnostic_fork(mask_cue=False):
    """Three hidden contexts. Fast motion hides the context until it is too late."""
    actions = ("rush", "inspect", "advance", "left", "middle", "right")
    goals = ("amber", "blue")
    starts = ("s0", "s1", "s2")
    transitions, observations = {}, {g: g for g in (*goals, "trap")}
    for i, start in enumerate(starts):
        fast, branch, probe, cue = f"fast{i}", f"fork{i}", f"probe{i}", f"cue{i}"
        observations.update({start: "start", fast: "fast", branch: "fork",
                             probe: "probe", cue: "cue" if mask_cue else cue})
        transitions[start, "rush"] = fast
        transitions[fast, "advance"] = branch
        for state in (branch, cue):
            for j, action in enumerate(actions[-3:]):
                transitions[state, action] = goals[(j - i) % 3] if (j - i) % 3 < 2 else "trap"
        transitions[start, "inspect"] = probe if i < 2 else "trap"
        transitions[probe, "inspect"] = cue
    transitions = {(s, a): transitions.get((s, a), s) for s in observations for a in actions}
    return transitions, observations, actions, starts, goals, 3


def room_map():
    from geomem_env.environment import aliased_rooms, sensory_alias_key

    env = aliased_rooms(size=3)
    transitions = {(s, a): env.step(s, a) for s in env.states for a in env.actions}
    observations = {s: sensory_alias_key(env, s) for s in env.states}
    return transitions, observations, env.actions, env.states, env.states, 8


def collect(transitions, observations, actions, starts, tapes, decisions, seed):
    rng = np.random.default_rng(seed)
    known, seen = {}, set()
    for _ in range(tapes):
        state = starts[int(rng.integers(len(starts)))]
        seen.add(state)
        for _ in range(decisions):
            action = actions[int(rng.integers(len(actions)))]
            successor = transitions[state, action]
            known[state, action] = successor
            seen.add(successor)
            state = successor
    return known, {s: observations[s] for s in seen}


def rollout(plan, actual, actual_observations, state, starts, horizon, branches, fallback):
    belief = plan.initial(starts, actual_observations[state])
    visited = {state}
    for t, default in enumerate(fallback):
        remaining = horizon - t
        action = plan.choose(belief, remaining, min(branches, remaining), default)
        _, children = plan.split(belief, action)
        state = actual[state, action]
        visited.add(state)
        belief = children.get(actual_observations[state], ())
    return visited


def run(environment, seed, tapes, decisions):
    transitions, observations, actions, starts, goals, horizon = environment
    table, emissions = collect(transitions, observations, actions, starts, tapes, decisions, seed)
    learned_goals = tuple(g for g in goals if g in emissions)
    fits = {g: ContingentGoal(table, emissions, actions, g) for g in learned_goals}
    reference = {g: ContingentGoal(transitions, observations, actions, g) for g in goals}
    rng = np.random.default_rng(seed)
    words = {s: tuple(actions[i] for i in rng.integers(len(actions), size=horizon)) for s in starts}
    modes = {"known_pose_continuation": 1, "one_future_observation": 2, "contingent": horizon}
    outcome = {}
    counts = Counter(starts=len(starts), registered_goals=len(goals), learned_goals=len(learned_goals),
                     sampled_rows=len(table), decisions=tapes * decisions)
    for name, depth in modes.items():
        stats = Counter()
        for start in starts:
            paths = {g: rollout(plan, transitions, observations, start, starts, horizon, depth, words[start])
                     for g, plan in fits.items()}
            for goal in goals:
                if start == goal or not reference[goal].reachable(start, horizon):
                    continue
                stats.update(eligible=1, modeled_goal=int(goal in fits))
                hit = goal in paths.get(goal, ())
                stats.update(arrivals=int(hit),
                             blind_hits=sum(goal in path for path in paths.values()), blind_draws=len(paths),
                             witnessed_miss=int(not hit and any(goal in path for path in paths.values())))
        outcome[name] = dict(stats)
    return dict(counts=counts, outcome=outcome)


def experiment():
    rooms = room_map()
    environments = {"delayed_fork": diagnostic_fork(), "masked_fork": diagnostic_fork(mask_cue=True),
                    "geomem_aliased_rooms": rooms}
    return {name: {str(tapes): [run(env, seed, tapes, 32) for seed in range(8)]
                   for tapes in (4, 16, 64)}
            for name, env in environments.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(experiment(), indent=2))
