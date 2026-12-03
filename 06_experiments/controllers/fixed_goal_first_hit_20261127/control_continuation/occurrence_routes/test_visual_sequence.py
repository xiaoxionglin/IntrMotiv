import numpy as np

from visual_sequence import SequenceIndex


def test_sequence_history_breaks_a_current_view_alias():
    a, b, square = np.eye(3, dtype=np.float32)
    packets = [dict(projection_input=np.asarray([a, square]), actions=[1]),
               dict(projection_input=np.asarray([b, square]), actions=[1])]
    index = SequenceIndex(packets, history=1)
    result = index.match([b, square], [1])
    assert result["history"].tolist() == [3]
    assert result["action_aligned"].tolist() == [3]


def test_references_exclude_tape_starts_without_a_complete_history():
    p = dict(projection_input=np.eye(2), actions=[0])
    idx = SequenceIndex([p, p], history=1)
    assert idx.references.tolist() == [1, 3]
