"""Evaluate optimistic and realized reachability on a noisy delayed-cue fork."""
import json

from score_contingent_goal import diagnostic_fork
from stochastic_contingency import StochasticContingency


def experiment():
    transition, observations, actions, starts, goals, horizon = diagnostic_fork()
    table = {pair: {successor: 1.} for pair, successor in transition.items()}
    prior = tuple((start, 1 / len(starts)) for start in starts)
    result = {}
    for reliability in (.5, .6, .75, .9, 1.):
        emission = {s: {obs: 1.} for s, obs in observations.items()}
        for s, other in (("cue0", "cue1"), ("cue1", "cue0")):
            emission[s] = {s: reliability, other: 1. - reliability}
        result[str(reliability)] = {}
        for goal in goals:
            solver = StochasticContingency(table, emission, actions, goal)
            result[str(reliability)][goal] = [
                dict(depth=depth, optimistic=solver.upper(prior, horizon, depth),
                     attained=solver.realized(prior, horizon, depth))
                for depth in (1, 2, horizon)
            ]
    return result


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
