"""Small exact checks for composing commands with a frozen worker."""

from itertools import product


def execute(worker, start, requests):
    state = start
    for goal in requests:
        state = worker[state][goal]
    return state


def test_switching_at_a_landmark_can_expand_reachability():
    # Request 0 can cross the first branch. Request 1 can reach reward
    # from its exit, but fails irreversibly if issued too early.
    worker = {
        "start": ("exit", "trap"),
        "exit": ("exit", "reward"),
        "trap": ("trap", "trap"),
        "reward": ("reward", "reward"),
    }
    outcomes = {
        requests: execute(worker, "start", requests)
        for requests in product(range(2), repeat=2)
    }
    assert outcomes[0, 0] == "exit"
    assert outcomes[1, 1] == "trap"
    assert outcomes[0, 1] == "reward"


def test_identical_landmark_labels_can_hide_opposite_command_effects():
    worker = {"left": ("reward", "trap"), "right": ("trap", "reward")}
    starts = ("left", "right")
    for goal in range(2):
        assert sum(execute(worker, s, [goal]) == "reward" for s in starts) == 1
    assert all(execute(worker, s, [g]) == "reward" for g, s in enumerate(starts))
