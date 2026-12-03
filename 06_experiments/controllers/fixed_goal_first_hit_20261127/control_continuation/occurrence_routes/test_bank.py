import numpy as np

from bank import OccurrenceBank


def test_occurrence_labels_align_with_successors_and_seal_tape_boundaries():
    def packet(x, y):
        return dict(actions=np.array([0]), state=np.array([17, 0]), winner=np.array([1, 0]),
                    sensor=np.array([[x], [y]]), logits=np.array([[x], [y]]),
                    position=np.array([[0, 0, 0], [100 * y, 0, 0]]))

    def route_class(features, state, actions, winner, terminal, goals):
        assert np.array_equal(state, [17, 17])
        assert np.array_equal(winner, [0, 0])
        assert terminal.all()
        return type("Worker", (), {"times": np.zeros((2, goals))})()

    bank = OccurrenceBank([packet(2, 0), packet(3, 5)], route_class)
    a, b = [dict(position=[x * 100, 0], sensor=[x], logits=[x]) for x in (0, 5)]
    for mode in ("sensory", "physical"):
        assert bank.label([a, b], 0, mode).tolist() == [True, False]
        assert bank.label([a, b], 1, mode).tolist() == [False, True]
