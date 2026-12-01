"""Check no hit-based stopping, terminal censoring and independent motor trace scoring."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch


HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize("terminal", [None, 2, 1])
def test_native_trace_and_independent_score(monkeypatch, terminal):
    monkeypatch.syspath_prepend(str(HERE.parent))
    monkeypatch.syspath_prepend(str(HERE))
    import acquire
    import starts

    scorer = runpy.run_path(str(HERE / "verify.py"))["score_tape"]
    stream = acquire.actions(0)
    assert len({acquire.actions(t).tobytes() for t in range(8)}) == 8
    signature = dict(__state=torch.zeros(2), __position=torch.ones(3), __rotation=torch.zeros(3),
                     observation=torch.tensor([5]))
    start = dict(seed=72515, prefix=[1] * 16, signature=signature)
    receipt = dict(source=16, signature_sha256=starts.signature_hash(signature), position=[1.]*3, rotation=[0.]*3)
    executed = []
    def advance(a):
        executed.append(a)
        return len(executed), len(executed) == terminal
    def encode(obs, state):
        scores = torch.zeros(1, 16)
        if obs:
            scores[0, 4] = scores[0, 7] = 1  # Canonical winner picks the lower ID.
        return None, scores, state
    cost = [0]
    def replay(seed, prefix):
        cost[0] += len(prefix)
        return 0, None
    api = dict(actor=None, replay=replay, advance=advance, encode=encode, signature=lambda *_:signature,
               decisions=lambda:cost[0]+len(executed), pose=lambda obs:(np.ones(3)+obs, np.zeros(3)))
    evaluator = SimpleNamespace(_same_signature=lambda a,b:starts.signature_hash(a)==starts.signature_hash(b),
                                current_core_dg=lambda actor, core:core)
    data = acquire.rollout(api, evaluator, start, stream)
    data["physical_done"] = np.asarray(data["physical_done"])
    row = scorer(data, stream, receipt)
    assert row["executed"] == (256 if terminal is None else terminal)
    assert row["first_winner"][4] == (None if terminal == 1 else 1)
    assert row["first_winner"][7] is None
    assert row["observed_successors"] == row["executed"] - int(terminal is not None)
    altered = dict(data, actions=(data["actions"] + 1) % 5)
    with pytest.raises(ValueError, match="motor tape"):
        scorer(altered, stream, receipt)
