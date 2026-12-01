"""Verify shared-path projections, goal-specific stopping and independent motor streams."""
from pathlib import Path
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


def load(monkeypatch, file):
    for folder in (HERE.parent, HERE.parent / "witness", HERE):
        monkeypatch.syspath_prepend(str(folder))
    for name in ("acquire", "verify", "uniform", "starts"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return runpy.run_path(str(HERE / file))


def test_streams_are_distinct_at_every_origin_and_from_prior_witness(monkeypatch):
    m = load(monkeypatch, "uniform.py")
    from acquire import actions

    streams = {m["stream"](s, d).tobytes() for s in range(72500, 72516) for d in (0, 16)}
    assert len(streams) == 32
    assert streams.isdisjoint({actions(i).tobytes() for i in range(8)})


def test_projected_physical_stopping_and_terminal(monkeypatch):
    m = load(monkeypatch, "audit.py")
    from verify import score_tape

    stream = m["stream"](72515, 16)
    scores = np.zeros((3, 16))
    scores[0, 4], scores[1, 7] = 1, 2
    pos = np.arange(3)[:, None] * np.ones((3, 3))
    data = dict(scores=scores, actions=stream[:3], position=pos, rotation=pos,
                physical_done=np.asarray(True), signature_sha256=np.asarray("origin-signature"))
    first = score_tape(data, stream, dict(source=4, position=[0]*3, rotation=[0]*3,
                                          signature_sha256="origin-signature"))
    assert first["first_winner"][4] == 0 and first["first_winner"][7] == 1
    assert first["first_winner"][3] is None and first["executed"] == 3 and first["observed_successors"] == 2
    class Atlas:
        def classify(self, positions):
            labels = np.zeros((3, 16))
            labels[1, 3] = labels[1, 4] = labels[1, 7] = 1
            return labels, np.array([[0, 0], [1, 1], [-1, -1]]), None
    physical = m["physical_projection"](scores, pos, first["first_winner"], Atlas())
    assert physical["mapped_entry"][4] is None and physical["mapped_entry"][7] == 1
    assert physical["unknown"][4] == physical["unknown"][7] == 0
    assert physical["mapped_entry"][3] == 1 and physical["unknown"][3] == 1
    assert physical["edges"] == [(4,7),(7,16)]
