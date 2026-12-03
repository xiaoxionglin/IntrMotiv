"""Audit matched exploration budgets and probe held-out transition coverage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from collect_branches import ARMS, BUDGET, REPLICATES, TAPES_PER_ARM
from pose_calibration import fold, transitions
from score import tapes


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_replica(work, binding, replica):
    packet = work / f"replica_{replica}"
    archive = packet / "tapes.npz"
    receipt = json.loads((packet / "receipt.json").read_text())
    if receipt != dict(binding=[*binding, replica], files={"tapes.npz": digest(archive)}):
        raise ValueError(f"Unverified exploration packet {replica}")
    with np.load(archive) as data:
        arms = {arm: [
            {key: data[f"{arm}_{t}_{key}"] for key in ("position", "rotation", "actions")}
            for t in range(TAPES_PER_ARM)
        ] for arm in ARMS}
    for uniform, targeted in zip(*[arms[a] for a in ARMS]):
        assert len(uniform["actions"]) == len(targeted["actions"]) == BUDGET
        for key in ("position", "rotation"):
            assert np.array_equal(uniform[key][0], targeted[key][0])
    return arms


def score(work, replicas):
    source = work.parent / "occurrence_bank_20261203_r1"
    binding = [digest(work / "release.sha256"), digest(source / "release.sha256")]
    primary = list(tapes(source))
    historic = [(block, transitions(tape, 100)) for block, tape in primary if block < 44]
    probe = [(44, transitions(tape, 100)) for block, tape in primary if block >= 44]
    base = Counter((origin, action) for _, rows in historic for origin, action, _ in rows)
    outputs = []
    for replica in replicas:
        arms = read_replica(work, binding, replica)
        for arm, packets in arms.items():
            supplement = [(-1, transitions(tape, 100)) for tape in packets]
            count = Counter((origin, action) for _, rows in supplement for origin, action, _ in rows)
            support = fold(historic + supplement + probe, 44, condition_on_previous=False)
            outputs.append(dict(replica=replica, arm=arm, decisions=sum(count.values()),
                                distinct=len(count), novel=len(count.keys() - base.keys()),
                                new_with_five=sum(base[key] < 5 <= base[key] + n for key, n in count.items()),
                                probe=support))
    return dict(binding=binding, base_probe=fold(historic + probe, 44, condition_on_previous=False),
                replicas=outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(score(args.work, [0] if args.preflight_only else REPLICATES), indent=2))
