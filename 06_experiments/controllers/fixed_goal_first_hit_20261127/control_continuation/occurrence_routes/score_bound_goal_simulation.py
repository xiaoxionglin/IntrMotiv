"""Measure which toy gains survive the same expansion budget as the native runner."""
from collections import Counter
import json

import numpy as np
from scipy.sparse import csr_matrix

from contingent_bounds import action_bounds, action_kernels, prefer_certified_improvement, reactive_lower_values
from contingent_goal import ContingentGoal
from pose_control import TransitionGraph
from relative_prospective import SEARCH_DEPTH, SEARCH_EXPANSIONS_PER_ACTION, SEARCH_MIN_MASS
from score_contingent_goal import collect, diagnostic_fork, room_map, run


def graph_model(table, observations, actions, goal, starts, horizon, arrival_slack):
    physical = [state for state in observations if state != goal]
    index = {state: i for i, state in enumerate([*physical, goal])}
    target = index[goal]
    graph = TransitionGraph(
        [index[s] for s, _ in table], [index[s] for s in table.values()],
        [actions.index(action) for _, action in table], size=len(index), actions=len(actions))
    flags = np.full(len(index), -1)
    flags[target] = 0
    _, continuation = graph.solve_regions(flags, choice=0, horizon=horizon, arrival_slack=arrival_slack)
    obs = {symbol: i for i, symbol in enumerate(dict.fromkeys(observations[s] for s in physical))}
    emissions = csr_matrix((np.ones(target), ([obs[observations[s]] for s in physical], np.arange(target))),
                           shape=(len(obs), target))
    prior = np.zeros(target)
    for state in starts:
        if state in index and state != goal:
            prior[index[state]] += 1
    if not prior.any():
        prior[:] = 1.
    kernels = action_kernels(graph)
    lower = reactive_lower_values(kernels, emissions, continuation, prior / prior.sum())
    q = np.stack([np.column_stack([matrix.T @ v for matrix in kernels])[:target] for v in continuation])
    return index, kernels, emissions, continuation, lower, q


def bounded_rollout(plan, model, transition, observations, start, starts, words, *, enable=True):
    index, kernels, emissions, continuation, lower, q = model
    belief = plan.initial(starts, observations[start])
    state = start
    path = {state}
    overrides = 0
    for t, default in enumerate(words):
        remaining = len(words) - t
        action = default
        if belief:
            weights = np.zeros(emissions.shape[1])
            for latent, count in belief:
                weights[index[latent]] = count
            weights /= weights.sum()
            expected = weights @ q[remaining - 1]
            if expected.max() > 0:
                incumbent = int(expected.argmax())
                selected = incumbent
                if enable:
                    intervals = action_bounds(weights, remaining, min(SEARCH_DEPTH, remaining), SEARCH_MIN_MASS,
                                              kernels, emissions, continuation, index[plan.goal], lower_q=lower,
                                              max_expansions=SEARCH_EXPANSIONS_PER_ACTION)
                    selected = prefer_certified_improvement(intervals, incumbent)
                action = plan.actions[selected]
                overrides += int(selected != incumbent)
        _, children = plan.split(belief, action)
        state = transition[state, action]
        path.add(state)
        belief = children.get(observations[state], ())
    return path, overrides


def evaluate(environment, seed, tapes, *, arrival_slack=False):
    transition, observations, actions, starts, goals, horizon = environment
    table, emissions = collect(transition, observations, actions, starts, tapes, 32, seed)
    rng = np.random.default_rng(seed)
    words = {s: tuple(actions[i] for i in rng.integers(len(actions), size=horizon)) for s in starts}
    learned = tuple(g for g in goals if g in emissions)
    reference = {g: ContingentGoal(transition, observations, actions, g) for g in goals}
    fits = {g: ContingentGoal(table, emissions, actions, g) for g in learned}
    models = {g: graph_model(table, emissions, actions, g, starts, horizon, arrival_slack) for g in learned}
    baseline, new, counts = Counter(), Counter(), Counter()
    for start in starts:
        paths = {g: bounded_rollout(fits[g], models[g], transition, observations, start, starts, words[start])
                 for g in learned}
        ordinary = {g: bounded_rollout(fits[g], models[g], transition, observations, start, starts, words[start],
                                       enable=False)[0] for g in learned}
        for goal in goals:
            if start == goal or not reference[goal].reachable(start, horizon):
                continue
            path, interventions = paths.get(goal, (set(), 0))
            hit = goal in path
            direct = goal in ordinary.get(goal, ())
            counts.update(eligible=1, gains=int(hit and not direct), losses=int(direct and not hit))
            baseline.update(arrivals=int(direct), blind_hits=sum(goal in p for p in ordinary.values()))
            new.update(arrivals=int(hit), blind_hits=sum(goal in p for p, _ in paths.values()),
                       overrides=interventions)
    return dict(counts, blind_draws=len(learned), baseline=baseline, bounded=new,
                full_reference=run(environment, seed, tapes, 32)["outcome"]["contingent"])


if __name__ == "__main__":
    cases = {"delayed_fork": diagnostic_fork(), "masked_fork": diagnostic_fork(True), "geomem_aliased_rooms": room_map()}
    print(json.dumps({
        label: {name: [evaluate(env, seed, 64, arrival_slack=use_slack) for seed in range(8)]
                for name, env in cases.items()}
        for label, use_slack in (("hit_probability", False), ("arrival_slack", True))
    }, indent=2))
