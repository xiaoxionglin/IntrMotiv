from rollout import arrival
from score_execution import MODES, score_pair


def test_identity_cannot_steer_between_occurrences_within_a_matched_start():
    points = [[0, 0], [600, 0]]
    endings = [[0, 0], [0, 0], [600, 0], [0, 0], [600, 0]]
    paths = []
    for (mode, choice), end in zip(MODES, endings):
        path = dict(mode=mode, choice=choice, position=[[300, 0], end],
                    actions=[1, 0], winners=[2, 2], native_done=True)
        path["physical"] = arrival(path, points)
        paths.append(path)
    result = score_pair(paths, points)
    assert result["identity"] == dict(intended_first=1, rival_first=1, target_arrivals=1)
    assert result["sensory"] == result["physical"] == dict(intended_first=2, rival_first=0, target_arrivals=2)
