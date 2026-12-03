from contingent_goal import ContingentGoal
from score_contingent_goal import diagnostic_fork


def test_a_one_observation_backup_can_still_take_the_blind_branch():
    transitions, observations, actions, starts, _, horizon = diagnostic_fork()
    plan = ContingentGoal(transitions, observations, actions, "amber")
    belief = plan.initial(starts, "start")
    shallow = plan.action_values(belief, horizon, 2)
    deep = plan.action_values(belief, horizon, horizon)
    assert shallow[:2] == [3, 2]
    assert deep[:2] == [1, 2]
    assert plan.choose(belief, horizon, 2, "left") == "rush"
    assert plan.choose(belief, horizon, horizon, "left") == "inspect"


def test_identical_cues_keep_the_same_fork_unresolvable():
    transitions, observations, actions, starts, _, horizon = diagnostic_fork(mask_cue=True)
    plan = ContingentGoal(transitions, observations, actions, "amber")
    assert plan.value(plan.initial(starts, "start"), horizon, horizon) == 1


def test_missing_transition_supplies_no_arrival_value():
    plan = ContingentGoal({}, {"origin": "here", "target": "there"}, ("left", "right"), "target")
    b = plan.initial(("origin",), "here")
    assert plan.action_values(b, 5, 5) == [0, 0]
    assert plan.choose(b, 5, 5, "right") == "right"
