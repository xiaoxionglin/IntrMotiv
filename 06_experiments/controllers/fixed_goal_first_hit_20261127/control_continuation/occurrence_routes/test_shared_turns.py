from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from pose_control import PoseModel
from shared_turns import SharedTurns


def test_missing_turn_opens_a_route_without_renormalizing_failure():
    def tape(origin, successor, action):
        pose = np.asarray([origin, successor])
        xy, yaw = pose[:, :2], pose[:, 2]
        return dict(position=xy, rotation=np.column_stack((yaw * 0, yaw, yaw * 0)), actions=[action])

    a, turned, goal = (300, 0, 0), (300, 0, 15), (0, 0, 15)
    training = [tape(a, a, 1), tape(turned, goal, 1),
                tape((600, 0, 0), (600, 0, 15), 0),
                tape((800, 0, 0), (800, 100, 15), 0)]
    base, filled = PoseModel(training), SharedTurns(training)
    policy, values = filled.solve([[0, 0], [1200, 0]], choice=0, horizon=2)
    origin = filled.index[(3, 0, 0)]
    assert values[2, origin] == .5
    assert policy[2, origin] == 0
    assert base.solve([[0, 0], [1200, 0]], choice=0, horizon=2)[1][2, origin] == 0
    assert not np.intersect1d(filled.turn_rows, np.flatnonzero(base.counts)).size
    counts = np.asarray(filled.counts)
    observed_turn = filled.rows % filled.actions == 0
    origins = filled.rows[observed_turn] // filled.actions
    localizer = SimpleNamespace(
        index=filled.index,
        transitions=[csr_matrix((1 / counts[filled.rows[observed_turn]],
                                 (filled.successors[observed_turn], origins)),
                                shape=(filled.size, filled.size))],
    )
    extended = filled.extend_filter(localizer)[0]
    assert extended[filled.index[(3, 0, 1)], origin] == .5
    assert (extended[:, origins] != localizer.transitions[0][:, origins]).nnz == 0
