import numpy as np

from pose_control import PoseModel, TransitionGraph


def test_composed_policy_prefers_reliable_actions_and_avoids_rival():
    x, j, target, rival = [300, 180, 0, 600]

    def tape(position, action):
        return dict(position=np.column_stack((position, np.zeros((len(position), 2)))),
                    rotation=np.zeros((len(position), 3)), actions=action)

    model = PoseModel([tape([x, j], [1]), tape([j, target], [0]),
                       tape([x, target], [0]), tape([x, rival], [0])], width=50)
    # Use a waypoint outside the conservative target interior.
    policy, values = model.solve([[0, 0], [600, 0]], choice=0, horizon=2)
    assert model.lookup([x, 0], 0, 1, policy) == 0
    assert model.lookup([x, 0], 0, 2, policy) == 1
    assert model.lookup([10000, 0], 0, 2, policy) == -1
    assert values[2].max() == 1


def test_earliest_policy_spends_no_slack_waiting():
    graph = TransitionGraph([0, 0], [0, 1], [0, 1], size=2, actions=2)
    policy, probability = graph.solve_regions(np.array([-1, 0]), choice=0, horizon=8)
    _, original_time = graph.arrival_moments(policy, probability)
    early, early_time = graph.arrival_moments(policy, probability, prefer_early=True)
    assert probability[8, 0] == 1
    assert (policy[8, 0], original_time[8, 0]) == (0, 8)
    assert (early[8, 0], early_time[8, 0]) == (1, 1)


def test_earliest_policy_retains_a_slower_more_reliable_action():
    graph = TransitionGraph([0, 0, 0, 1], [2, 3, 1, 2], [0, 0, 1, 1], size=4, actions=2)
    policy, probability = graph.solve_regions(np.array([-1, -1, 0, 1]), choice=0, horizon=2)
    early, moment = graph.arrival_moments(policy, probability, prefer_early=True)
    assert (early[2, 0], probability[2, 0], moment[2, 0]) == (1, 1, 2)


def test_target_only_planning_can_cross_the_rival():
    tape = dict(position=np.array([[400, 0], [800, 0], [1200, 0]]),
                rotation=np.zeros((3, 3)), actions=[0, 1])
    model = PoseModel([tape])
    points = [[1200, 0], [800, 0]]
    ordered, probability = model.solve(points, 0, horizon=2)
    target_only, arrival = model.solve(points, 0, horizon=2, avoid_rival=False)
    assert (ordered[2, 0], probability[2, 0]) == (-1, 0)
    assert (target_only[2, 0], arrival[2, 0]) == (0, 1)
    assert model.belief_action(np.array([0., 1., 0.]), arrival[0], points, 0, avoid_rival=False) == 1


def test_retry_risk_only_updates_the_attempted_action():
    def tape(destination, action):
        return dict(position=np.array([[400, 0], destination]),
                    rotation=np.zeros((2, 3)), actions=[action])

    model = PoseModel([tape([0, 0], 0), tape([800, 0], 1)])
    belief = np.array([1., 0., 0.])
    continuation = np.array([0.4, 1., 0.8])
    points = [[0, 0], [1600, 0]]
    assert model.belief_action(belief, continuation, points, 0) == 0
    assert model.belief_action(belief, continuation, points, 0, retry_risk=(0, 0.1)) == 0
    assert model.belief_action(belief, continuation, points, 0, retry_risk=(0, 0.7)) == 1
    assert model.belief_action(belief, continuation, points, 0, retry_risk=(2, 0.7)) == 0


def test_uniform_hidden_deadline_charges_for_waiting():
    graph = TransitionGraph([0, 0], [0, 1], [0, 1], size=2, actions=2)
    flags = np.array([-1, 0])
    ordinary, p = graph.solve_regions(flags, choice=0, horizon=4)
    anytime, score = graph.solve_regions(flags, choice=0, horizon=4, arrival_slack=True)
    assert ordinary[4, 0] == 0 and p[4, 0] == 1
    assert anytime[4, 0] == 1 and score[4, 0] == 4/5
    assert score[3, 0] == 3/5


def test_arrival_slack_makes_stalled_progress_lose_to_equal_length_alternative():
    def tape(destination, action):
        return dict(position=np.array([[400, 0], destination]),
                    rotation=np.zeros((2, 3)), actions=[action])

    model = PoseModel([tape([0, 0], 0), tape([0, 0], 1)])
    points = [[0, 0], [1600, 0]]
    belief = np.array([1., 0.])
    _, baseline = model.solve(points, 0, horizon=4)
    _, slack = model.solve(points, 0, horizon=4, arrival_slack=True)
    adjustment = (0, 0.2)
    assert model.belief_action(belief, baseline[3], points, 0, retry_risk=adjustment) == 0
    assert model.belief_action(belief, slack[3], points, 0) == 0
    assert model.belief_action(belief, slack[3], points, 0, retry_risk=adjustment) == 1
