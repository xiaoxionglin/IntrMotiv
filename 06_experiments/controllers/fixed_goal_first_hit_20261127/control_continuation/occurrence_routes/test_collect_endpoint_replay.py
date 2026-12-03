import numpy as np

from arrival_events import ArrivalEvents
from collect_endpoint_replay import REPLICAS, plan, uniform_word
from pose_control import PoseModel


def tape(x, a):
    return dict(position=np.column_stack((x, np.zeros(len(x)))),
                rotation=np.zeros((len(x), 2)), actions=a)


def test_native_collection_plan_covers_every_command_once():
    expected = {(g, c) for g in range(16) for c in (0, 1)}
    planned = plan(0, pilot=True) + [command for replica in REPLICAS for command in plan(replica)]
    assert len(planned) == len(expected) and set(planned) == expected
    assert len(uniform_word(0, 0, 0)) == 128


def test_equal_length_data_can_cover_or_miss_a_deployed_transition():
    base = [tape([800, 400], [0])]
    relevant = tape([400, 0], [1])
    irrelevant = tape([900, 1200], [1])
    scores = []
    for addition in (relevant, irrelevant):
        packets = base + [addition]
        graph = PoseModel(packets)
        start = graph.index[(8, 0, 0)]
        _, value = ArrivalEvents(graph, packets).solve([[0, 0], [1600, 0]], 0, horizon=2)
        scores.append(value[2, start])
    assert scores == [1, 0]
