from landmark_bridge import LandmarkBridge, spread


def test_bounded_landmark_gain_ignores_travel_from_irrelevant_origins():
    nodes = list("suvgx")
    edges = [("s", "u"), ("v", "g")]
    value = LandmarkBridge(nodes, edges, ["s"], ["g"], horizon=3)
    assert value.gain("u", "v") == 1
    assert value.gain("x", "v") == 0
    assert LandmarkBridge(nodes, edges, ["s"], ["g"], horizon=2).gain("u", "v") == 0


def test_occurrence_anchors_cover_separated_example_positions():
    a, b, c = (0, 0, 0), (1, 0, 0), (9, 0, 0)
    assert spread([a, b, a, c], count=2) == [a, c]


def test_discount_values_shortcuts_even_when_landmarks_are_already_reachable():
    nodes = list("suvg")
    edges = [("s", "u"), ("u", "v"), ("v", "g")]
    value = LandmarkBridge(nodes, edges, ["s"], ["g"], horizon=3, discount=.5)
    assert value.gain("s", "g") == .5 - .125
    assert value.gain("s", "u") == 0
