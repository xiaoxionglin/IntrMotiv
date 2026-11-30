from deadline_profile import observed_prefix, profile
from hpc_runs.first_hit_control.aggregate_evaluation import first_before_interval


def test_unseen_terminal_counts_only_after_last_observed_decision():
    absent = dict(issued=True, elapsed=4, censored=True, hit_time=None)
    target = dict(absent, elapsed=4, censored=False, hit_time=3)
    def order(left, right, deadline):
        return first_before_interval(observed_prefix(left, deadline), observed_prefix(right, deadline), deadline)
    assert order(absent, absent, 3) == (0, 0)
    assert order(absent, absent, 4) == (0, 1)
    assert order(target, absent, 2) == (0, 0)
    assert order(target, absent, 3) == (1, 1)
    assert order(target, absent, 5) == (1, 1)
    assert order(dict(issued=False), absent, 3) == (0, 1)


def test_matched_switch_counts_with_own_command_stopping():
    index = {}
    # Both blind commands execute the same path 0 -> 1 -> 2 before stopping.
    # The directed controller sends either choice to its own target on decision one.
    for policy in ("blind", "directed"):
        for command in (1, 2):
            for target in (1, 2):
                if policy == "blind":
                    end = command
                    time = target if target <= end else None
                else:
                    end = 1
                    time = 1 if target == command else None
                index[policy, 0, 0, command, target] = dict(issued=True, elapsed=end, hit_time=time, censored=False)
    for policy, favorable in (("blind", 0), ("directed", 2)):
        measured = profile(index, policy, [0], range(3), 1, deadlines=(1, 2))
        for row in measured.values():
            assert row["pairs"] == 2 and row["favorable"] == favorable
            assert row["adverse"] == row["unresolved"] == 0
            assert row["unchanged"] == 2 - favorable
            assert row["by_goal"][0]["pairs"] == 0
