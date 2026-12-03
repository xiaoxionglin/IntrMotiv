import numpy as np
from scipy.sparse import csr_matrix

from contingent_bounds import action_bounds, action_kernels, certified_action
from pose_control import TransitionGraph
from score_contingent_goal import diagnostic_fork
from stochastic_contingency import StochasticContingency


def test_pruned_bounds_are_conservative_and_full_search_resolves_action():
    # State 0 can inspect (action 0) to inspect state 1, or reach target directly
    # (action 1). State 1 always reaches target, at one decision of extra cost.
    origin = np.array([0, 0, 1, 1])
    destination = np.array([1, 2, 2, 2])
    chosen = np.array([0, 1, 0, 1])
    graph = TransitionGraph(origin, destination, chosen, size=3, actions=2)
    _, value = graph.solve_regions(np.array([-1, -1, 0]), choice=0, horizon=2, arrival_slack=True)
    env = csr_matrix(np.eye(2))
    t = action_kernels(graph)
    one = action_bounds(np.array([1., 0.]), 2, 1, 0., t, env, value, 2)
    exact = action_bounds(np.array([1., 0.]), 2, 2, 0., t, env, value, 2)
    pruned = action_bounds(np.array([1., 0.]), 2, 2, 2., t, env, value, 2)
    assert np.allclose(exact[:, 0], exact[:, 1])
    assert np.all(one[:, 0] <= exact[:, 0]) and np.all(one[:, 1] >= exact[:, 1])
    assert np.allclose(pruned, one)
    assert certified_action(exact) == certified_action(one) == 1


def test_overlap_remains_unresolved():
    assert certified_action(np.array([[.2, .8], [.3, .7]])) == -1


def test_sparse_search_matches_noisy_fork_oracle_at_all_depths():
    transition, observations, actions, starts, goals, horizon = diagnostic_fork()
    goal = goals[0]
    states = [s for s in observations if s != goal] + [goal]
    index = {s: i for i, s in enumerate(states)}
    target = index[goal]
    table = {pair: {s: 1.} for pair, s in transition.items()}
    emissions = {s: {o: 1.} for s, o in observations.items()}
    emissions.update(cue0={"cue0": .9, "cue1": .1}, cue1={"cue0": .1, "cue1": .9})
    oracle = StochasticContingency(table, emissions, actions, goal)
    graph = TransitionGraph(
        [index[s] for s, _ in transition],
        [index[s] for s in transition.values()],
        [actions.index(a) for _, a in transition], size=len(states), actions=len(actions))
    flags = np.full(len(states), -1)
    flags[target] = 0
    _, continuation = graph.solve_regions(flags, choice=0, horizon=horizon)
    symbols = sorted({o for s in states[:-1] for o in emissions[s]})
    sparse = csr_matrix([[emissions[s].get(o, 0.) for s in states[:-1]] for o in symbols])
    belief = np.zeros(target)
    belief[[index[s] for s in starts]] = 1 / len(starts)
    prior = tuple((s, 1 / len(starts)) for s in starts)
    kernels = action_kernels(graph)
    for depth in (1, 2, 3):
        bounds = action_bounds(belief, horizon, depth, 0., kernels, sparse, continuation, target)
        assert np.allclose(bounds[:, 1], oracle.action_values(prior, horizon, depth))
    assert np.allclose(bounds[:, 0], bounds[:, 1])
    assert certified_action(bounds) == actions.index("inspect")
