"""Evaluate one fixed observation policy under nominal and shifted graph models."""
import json

from score_contingent_goal import diagnostic_fork
from stochastic_contingency import StochasticContingency


def fork_model(reliability, blockage, goal):
    transition, observations, actions, starts, _, horizon = diagnostic_fork()
    table = {pair: {successor: 1.} for pair, successor in transition.items()}
    for start in starts[:2]:
        pair = start, "inspect"
        successor = transition[pair]
        table[pair] = {successor: 1. - blockage, "trap": blockage}
    emissions = {state: {symbol: 1.} for state, symbol in observations.items()}
    for cue, other in (("cue0", "cue1"), ("cue1", "cue0")):
        emissions[cue] = {cue: reliability, other: 1. - reliability}
    prior = tuple((start, 1 / len(starts)) for start in starts)
    return StochasticContingency(table, emissions, actions, goal), prior, horizon


def attained(nominal, actual, model_belief, true_belief, horizon, first_action=None):
    if horizon == 0 or not true_belief:
        return 0.
    if first_action is None:
        values = nominal.action_values(model_belief, horizon, horizon)
        first_action = nominal.actions[max(range(len(values)), key=values.__getitem__)]
    _, nominal_branches = nominal.named_split(model_belief, first_action)
    hit, actual_branches = actual.named_split(true_belief, first_action)
    return hit + sum(attained(nominal, actual, nominal_branches.get(symbol, ()), child, horizon - 1)
                     for symbol, child in actual_branches.items())


def guard(nominal, prior, horizon, incumbent, nominated, candidates):
    comparisons = []
    for model in candidates:
        selected = attained(nominal, model, prior, prior, horizon, nominated)
        index = model.actions.index(incumbent)
        incumbent_upper = model.action_values(prior, horizon, horizon)[index]
        comparisons.append(selected - incumbent_upper)
    return min(comparisons) > 1e-12, comparisons


def experiment():
    nominal, prior, horizon = fork_model(.9, 0., "amber")
    values = nominal.action_values(prior, horizon, horizon)
    nominated = nominal.actions[max(range(len(values)), key=values.__getitem__)]
    incumbent = "rush"
    shifts = []
    for reliability in (.2, .5, .75, .9):
        for blockage in (0., .3, .6):
            actual, _, _ = fork_model(reliability, blockage, "amber")
            shifts.append(dict(
                reliability=reliability, blockage=blockage,
                nominated=attained(nominal, actual, prior, prior, horizon, nominated),
                incumbent=attained(nominal, actual, prior, prior, horizon, incumbent),
            ))
    families = {
        "clean": [(.75, 0.), (.9, .1)],
        "cue_shift": [(.2, 0.), (.9, 0.)],
        "contact_shift": [(.9, 0.), (.9, .6)],
    }
    guarded = {}
    for name, family in families.items():
        models = [fork_model(reliability, blockage, "amber")[0] for reliability, blockage in family]
        override, margin = guard(nominal, prior, horizon, incumbent, nominated, models)
        guarded[name] = dict(family=family, override=override, model_margins=margin)
    return dict(nominated=nominated, incumbent=incumbent,
                predicted=values[nominal.actions.index(nominated)],
                shifts=shifts, guarded=guarded)


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
