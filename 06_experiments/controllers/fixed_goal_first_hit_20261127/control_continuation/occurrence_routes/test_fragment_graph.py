import numpy as np

from fragment_graph import FragmentGraph


def tape(positions, actions):
    xy = np.column_stack((positions, np.zeros(len(positions))))
    return dict(position=xy, rotation=np.zeros((len(positions), 3)), actions=actions)


def test_fragment_preserves_dependence_on_which_origin_entered_the_junction():
    graph = FragmentGraph([tape([400, 200, 0], [1, 0]), tape([800, 200, 1200], [1, 0])])
    points = [[0, 0], [1200, 0]]
    _, base = graph.solve(points, 0, horizon=2)
    chosen, values = graph.solve_fragments(points, 0, horizon=2)
    origin = graph.index[(4, 0, 0)]
    assert base[2, origin] == .5
    assert values[2, origin] == 1
    assert chosen[2, origin] == graph.actions + graph.actions


def test_fragment_that_crosses_the_rival_cannot_claim_a_later_target():
    graph = FragmentGraph([tape([400, 1200, 0], [0, 0])])
    chosen, values = graph.solve_fragments([[0, 0], [1200, 0]], 0, horizon=2)
    origin = graph.index[(4, 0, 0)]
    assert values[2, origin] == 0
    assert chosen[2, origin] == -1
