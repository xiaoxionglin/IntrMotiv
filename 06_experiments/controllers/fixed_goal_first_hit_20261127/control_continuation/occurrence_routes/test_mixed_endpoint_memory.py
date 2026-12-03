from collections import Counter

from arrival_events import ArrivalEvents
from mixed_endpoint_memory import assignments
from pose_control import PoseModel
from test_collect_endpoint_replay import tape


def test_each_split_keeps_one_tape_per_pair_and_balances_every_start():
    first, second = assignments()
    assert all(a != b for a, b in zip(first, second, strict=True))
    for variant in (first, second):
        for i in range(0, 32, 8):
            assert Counter(variant[i:i + 8]) == {"replay": 4, "uniform": 4}


def test_mixed_memory_can_complete_a_route_with_equal_tape_count():
    start, link = tape([800, 400], [0]), tape([400, 0], [1])
    other = tape([1000, 1100], [2])
    values = []
    for archive in ([start, other], [other, link], [start, link]):
        model = PoseModel(archive)
        _, continuation = ArrivalEvents(model, archive).solve([[0, 0], [1600, 0]], 0, horizon=2)
        start_id = model.index.get((8, 0, 0))
        values.append(0 if start_id is None else continuation[2, start_id])
    assert values == [0, 0, 1]
