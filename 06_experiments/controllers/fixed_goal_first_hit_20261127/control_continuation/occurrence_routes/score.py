"""Cross-start physical grounding of frozen reward-free endpoint observations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def entry_indices(winner):
    """Use one sample per observed winner run, excluding the initial observation."""
    return np.flatnonzero((winner[1:] < 16) & (winner[1:] != winner[:-1])) + 1


def tapes(root):
    release = hashlib.sha256((root / "release.sha256").read_bytes()).hexdigest()
    for block in range(32, 48):
        for tape in range(4):
            path = root / "tapes" / f"{block}_{tape}"
            archive = path / "tape.npz"
            receipt = json.loads((path / "receipt.json").read_text())
            assert receipt["binding"][0] == release and receipt["binding"][2:] == [block, tape]
            assert receipt["files"] == {"tape.npz": hashlib.sha256(archive.read_bytes()).hexdigest()}
            with np.load(archive) as data:
                assert data["position"].shape == (257, 3) and len(data["actions"]) == 256
                yield block, dict(data)


def load(root):
    arrays = []
    for block, data in tapes(root):
        i = entry_indices(data["winner"])
        arrays.append(dict(block=np.full(len(i), block), winner=data["winner"][i],
                           pose=data["position"][i, :2], sensor=data["sensor"][i],
                           logits=data["logits"][i]))
    return {key: np.concatenate([a[key] for a in arrays]) for key in arrays[0]}


def scaled(features, train, test):
    ref = features[train]
    scale = ref.std(axis=0)
    active = scale > 1e-8
    if not active.any():
        return np.zeros((len(train), 1)), np.zeros((len(test), 1))
    norm = scale[active] * np.sqrt(active.sum())
    center = ref[:, active].mean(axis=0)
    return (ref[:, active] - center) / norm, (features[test][:, active] - center) / norm


def distances(reference_pose, query_pose, sensor, sensor_query, raw, raw_query):
    poses = {"bypass": reference_pose[cKDTree(sensor).query(sensor_query)[1]],
             "bypass_and_logits": reference_pose[cKDTree(np.column_stack((sensor, raw))).query(
                 np.column_stack((sensor_query, raw_query)))[1]]}
    baseline = np.linalg.norm(reference_pose[None] - query_pose[:, None], axis=2)
    return dict(identity=baseline, position_oracle=baseline.min(axis=1),
                **{name: np.linalg.norm(value - query_pose, axis=1) for name, value in poses.items()})


def score(d):
    result = []
    for g in range(16):
        mask = d["winner"] == g
        row = dict(goal=g, queries=int(mask.sum()), supported=0, within_100={}, within_200={})
        for block in range(32, 48):
            train = np.flatnonzero(mask & (d["block"] != block))
            test = np.flatnonzero(mask & (d["block"] == block))
            if not len(train) or not len(test):
                continue
            row["supported"] += len(test)
            pairs = distances(d["pose"][train], d["pose"][test],
                              *scaled(d["sensor"], train, test), *scaled(d["logits"], train, test))
            for radius in (100, 200):
                hits = row[f"within_{radius}"]
                for name, distance in pairs.items():
                    inside = distance <= radius
                    # Expected count for uniform draws from same-DG references.
                    hits[name] = hits.get(name, 0) + float(
                        inside.mean(axis=1).sum() if inside.ndim == 2 else inside.sum()
                    )
        result.append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(load(args.bank)), indent=2))
