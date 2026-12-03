"""Measure physical grounding of existing rectified DG scores on signed uniform tapes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score import entry_indices, score


def run(root, manifest):
    pools = {k: [] for k in ("block", "winner", "pose", "sensor", "logits")}
    records = json.loads(manifest.read_text())["records"]
    assert {row["block"] for row in records} == set(range(32))
    seeds = sorted({row["seed"] for row in records})
    assert len(seeds) == 16
    for row in records:
        if not row["attained"]:
            continue
        tape = root / "tapes" / str(row["block"]) / "tape.npz"
        assert hashlib.sha256(tape.read_bytes()).hexdigest() == row["tape_sha256"]
        with np.load(tape) as data:
            scores = data["scores"]
            assert scores.shape == (row["observed_successors"] + 1, 16)
            winner = np.where(scores.max(axis=1) > 0, scores.argmax(axis=1), 16)
            i = entry_indices(winner)
            pools["block"].append(np.full(len(i), 32 + seeds.index(row["seed"])))
            pools["winner"].append(winner[i])
            pools["pose"].append(data["position"][i, :2])
            pools["sensor"].append(scores[i])
            pools["logits"].append(np.zeros((len(i), 1)))
    result = score({key: np.concatenate(value) for key, value in pools.items()})
    for row in result:
        for radius in (100, 200):
            counts = row[f"within_{radius}"]
            if counts:
                counts["rectified_DG"] = counts.pop("bypass")
                assert counts.pop("bypass_and_logits") == counts["rectified_DG"]
    return dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                executed_tapes=sum(row["attained"] for row in records), by_goal=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uniform_root", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.uniform_root, args.manifest), indent=2))
