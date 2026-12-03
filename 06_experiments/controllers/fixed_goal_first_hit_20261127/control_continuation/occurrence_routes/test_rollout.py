from rollout import arrival


def test_arrival_uses_physical_entry_even_when_the_dg_stays_the_same():
    targets = [[0, 0], [600, 0]]
    path = dict(position=[[300, 0], [400, 0], [0, 0]], winners=[2, 2, 2])
    assert arrival(path, targets) == dict(times=[2, 1], first=1, already_inside=False)
    assert arrival(dict(position=[[0, 0]]), targets)["already_inside"]
    assert arrival(dict(position=[[300, 0]]), targets)["first"] is None
