from visual_context import ConditionalTransitions, context_keys


def test_history_is_past_only_and_never_uses_the_action_about_to_be_chosen():
    assert context_keys([2, 1, 2], [4, 3], "view_action") == [(2, -1, -1), (1, 2, 4), (2, 1, 3)]


def test_backoff_checks_independent_tapes_rather_than_repeated_views_from_one():
    model = ConditionalTransitions()
    model.observe((1, 3), 0, 3, 0)
    model.observe((1, 3), 0, 3, 0)
    assert model.distribution((1, 3), 0, min_tapes=2) is None
    model.observe((1, 3), 0, 2, 1)
    assert model.distribution((1, 3), 0, min_tapes=2) == {3: 2, 2: 1}
