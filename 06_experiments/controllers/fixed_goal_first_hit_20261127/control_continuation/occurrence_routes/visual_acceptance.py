"""Test viewpoint examples and absolute acceptance for physical command labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from label_projection import lookup, normalized
from score import entry_indices, tapes

FRACTIONS = (0.05, 0.1, 0.25)
WINDOWS = (0, 2, 4)


def view_rows(index, tape_start, tape_end, radius):
    return np.arange(max(index - radius, tape_start), min(index + radius, tape_end - 1) + 1)


def tail_probability(calibration, distances):
    """Empirical fraction of background observations at least as similar."""
    if not len(calibration):
        raise ValueError("No reference observations for an acceptance threshold")
    return np.searchsorted(np.sort(calibration), distances, side="right") / len(calibration)


def load(capture):
    records = []
    offset = 0
    for block, tape in tapes(capture):
        n = len(tape["winner"])
        entry = np.zeros(n, bool)
        entry[entry_indices(tape["winner"])] = True
        records.append(dict(block=np.full(n, block), start=np.full(n, offset), end=np.full(n, offset + n),
                            position=tape["position"], sensor=tape["sensor"], logits=tape["logits"],
                            winner=tape["winner"], entry=entry, projection=tape["projection_input"]))
        offset += n
    result = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    result["projection"] = normalized(result["projection"].astype(np.float32))
    return result


def exemplars(data, goal, targets):
    """Find the exact registered DG-entry rows inside the replayed buffers."""
    eligible = np.flatnonzero(data["entry"] & (data["winner"] == goal))
    candidates = {k: data[k][eligible] for k in ("block", "position", "sensor", "logits")}
    return [int(eligible[lookup(candidates, target)]) for target in targets]


def classify(d, references, palette, windows):
    for radius in windows:
        matching = []
        for i in references:
            cluster = view_rows(i, d["start"][i], d["end"][i], radius)
            matching.append(1 - (d["projection"] @ d["projection"][cluster].T).max(axis=1))
        yield radius, np.column_stack(matching)[palette]


def score(d, panel):
    result = []
    for item in panel:
        g, targets = item["goal"], item["targets"]
        if len(targets) != 2:
            continue
        exemplars_idx = exemplars(d, g, targets)
        palette = np.flatnonzero(
            (d["winner"] == g) & (np.arange(len(d["winner"])) != d["start"])
            & ~np.isin(d["block"], [t["reference_block"] for t in targets])
        )
        blocks = d["block"][palette]
        pose = d["position"][palette, :2]
        centers = np.array([t["position"] for t in targets])
        near = np.linalg.norm(pose[:, None] - centers[None], axis=-1) <= 200
        modes = []
        for radius, distances in classify(d, exemplars_idx, palette, WINDOWS):
            percentile = np.empty_like(distances)
            for block in np.unique(blocks):
                query = blocks == block
                for target in (0, 1):
                    percentile[query, target] = tail_probability(
                        distances[~query, target], distances[query, target])
            for fraction in FRACTIONS:
                accepts = (percentile <= fraction) & (percentile < percentile[:, ::-1])
                modes.append(dict(radius=radius, background_fraction=fraction,
                                  correct=int((accepts & near).sum()),
                                  rival=int((accepts & near[:, ::-1]).sum()),
                                  neither=int((accepts & ~near.any(axis=1)[:, None]).sum()),
                                  accepted=int(accepts.sum())))
        result.append(dict(goal=g, queries=len(palette), true_labels=int(near.sum()), configurations=modes))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(load(args.capture), json.loads(args.panel.read_text())), indent=2))
