import numpy as np

from stall_observation import corrected_action_value, same_action_counts, stall_threshold


def test_blocked_shortcut_can_yield_to_detour_without_banning_retries():
    # The shortcut exits directly into the target. Failure leaves the
    # continuation unchanged. The detour has a lower, steady success value.
    detour = 0.7
    prior_action = corrected_action_value(0.9, 1.0, 0.4)
    weak_failure_evidence = corrected_action_value(0.65, 1.0, 0.4)
    strong_failure_evidence = corrected_action_value(0.1, 1.0, 0.4)
    assert prior_action > detour and weak_failure_evidence > detour > strong_failure_evidence


def test_threshold_does_not_split_tied_observations():
    d = np.array([0., .1, .1, .5])
    stalled = np.array([True, True, False, False])
    threshold = stall_threshold(d, stalled)
    assert threshold == 0.
    assert (d <= threshold).tolist() == [True, False, False, False]


def test_same_action_diagnostic_excludes_action_changes():
    a = np.array([0, 0, 0, 1, 0, 0])
    f = np.array([False, True, True, True, True, False])
    assert same_action_counts(a, f, 0) == [[1, 1], [2, 1]]


def test_planning_with_persistent_blockage_improves_both_toy_commands():
    """Each requested goal has a shortcut and a two-action detour."""
    from functools import lru_cache

    prior_blocked = 0.1
    failure_if_open, failure_if_blocked = 0.05, 0.98
    detour_success = 0.8

    @lru_cache(None)
    def assumed_plan(remaining, blocked, update):
        if not remaining:
            return 0., False
        failure = (1 - blocked) * failure_if_open + blocked * failure_if_blocked
        conditional = blocked * failure_if_blocked / failure if update else blocked
        continuation, _ = assumed_plan(remaining - 1, conditional, update)
        shortcut = 1 - failure + failure * continuation
        if remaining >= 2 and detour_success > shortcut:
            return detour_success, True
        return shortcut, False

    def execute(update, rng):
        # Both policies see identical obstacle contexts and random outcomes.
        blocked = rng.random((2, 4000)) < prior_blocked
        shortcut_draws = rng.random((*blocked.shape, 4))
        detour_draws = rng.random(blocked.shape)
        picked = np.zeros_like(blocked)
        for goal in (0, 1):
            for trial in range(blocked.shape[1]):
                estimate = prior_blocked
                true_failure = failure_if_blocked if blocked[goal, trial] else failure_if_open
                for attempt in range(4):
                    _, detour = assumed_plan(4 - attempt, estimate, update)
                    if detour:
                        picked[goal, trial] = detour_draws[goal, trial] < detour_success
                        break
                    if shortcut_draws[goal, trial, attempt] >= true_failure:
                        picked[goal, trial] = True
                        break
                    if update:
                        failure = (1 - estimate) * failure_if_open + estimate * failure_if_blocked
                        estimate *= failure_if_blocked / failure
        return picked.sum(axis=1)

    baseline = execute(False, np.random.default_rng(42))
    adaptive = execute(True, np.random.default_rng(42))
    assert np.all(adaptive > baseline + 180), (baseline, adaptive)


def test_retry_risk_uses_the_previous_visual_cue_to_reweight_only_that_action():
    from stall_observation import RetryRisk, normalized_views

    packets = []
    position = np.column_stack(([0, 0, 0, 0, 100, 200, 300], np.zeros(7)))
    views = [[1, 0], [1, 0], [1, 0], [1, 0], [0, 1], [1, 0], [0, 1]]
    for action in range(5):
        packets.append(dict(position=position, projection_input=views, actions=np.full(6, action)))
    model = RetryRisk(packets)
    earlier, different = normalized_views([[1, 0], [0, 1]])
    action, risk = model.estimate(earlier, earlier, 3)
    assert action == 3 and 0.4 < risk < 0.5
    assert model.estimate(earlier, different, 3) is None
    assert model.estimate(None, earlier, None) is None
