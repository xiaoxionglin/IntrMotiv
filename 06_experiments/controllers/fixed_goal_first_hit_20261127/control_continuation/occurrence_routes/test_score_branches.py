import json

import numpy as np
import pytest

from collect_branches import ARMS, BUDGET, TAPES_PER_ARM
from score_branches import digest, read_replica


def test_audit_rejects_mismatched_budget_even_for_authenticated_data(tmp_path):
    p = tmp_path / "replica_0"
    p.mkdir()
    m = np.zeros((BUDGET + 1, 3))
    data = {f"{arm}_{t}_{k}": val for arm in ARMS for t in range(TAPES_PER_ARM)
            for k, val in (("position", m), ("rotation", m), ("actions", np.zeros(BUDGET, dtype=int)))}
    archive = p / "tapes.npz"

    def write():
        np.savez(archive, **data)
        (p / "receipt.json").write_text(json.dumps(
            dict(binding=["test", 0], files={"tapes.npz": digest(archive)})))

    write()
    assert len(read_replica(tmp_path, ["test"], 0)["targeted"]) == TAPES_PER_ARM
    data["targeted_0_actions"] = np.zeros(BUDGET - 1, dtype=int)
    write()
    with pytest.raises(AssertionError):
        read_replica(tmp_path, ["test"], 0)
