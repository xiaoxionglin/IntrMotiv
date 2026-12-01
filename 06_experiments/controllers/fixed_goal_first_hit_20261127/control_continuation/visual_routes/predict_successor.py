"""Diagnostic only: cross-reset prediction of an observed action's next DG winner."""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from pack import (TAPE_LIST, TAPE_RELEASE, VISUAL_SOURCE, digest, make_banks,
                  transform, transition_rows)


def candidate_keys(rows):
    """The first key always exists. History restarts at every tape boundary."""
    for i, (state, action) in enumerate(zip(rows["state"], rows["action"])):
        key = (int(state), int(action))
        history = None
        if i and not rows["terminal"][i - 1]:
            history = (*key, int(rows["state"][i - 1]), int(rows["action"][i - 1]))
        yield key, history


def match_groups(train, test):
    origins, queries = defaultdict(list), defaultdict(list)
    for i, (key, history) in enumerate(candidate_keys(train)):
        origins[key].append(i)
        if history is not None:
            origins[history].append(i)
    for j, (key, history) in enumerate(candidate_keys(test)):
        selected = history if history in origins else key
        if selected in origins:
            queries[selected].append(j)
    return [(np.array(origins[key]), np.array(targets), len(key) == 4)
            for key, targets in queries.items()]


def nearest(train_features, test_features, groups):
    chosen = np.full(len(test_features), -1, dtype=np.int32)
    for origins, targets, _ in groups:
        if len(origins) == 1:
            chosen[targets] = origins[0]
            continue
        x = train_features[origins].astype(np.float64)
        q = test_features[targets].astype(np.float64)
        distance, idx = cKDTree(x).query(q, k=2)
        best = idx[:, 0].copy()
        # Stable tie break across score spaces: earliest tape/decision in training order.
        for j in np.flatnonzero(distance[:, 0] == distance[:, 1]):
            best[j] = np.square(x - q[j]).sum(axis=1).argmin()
        chosen[targets] = origins[best]
    return chosen


def evaluate(packets):
    n = sum(len(p["actions"]) for p in packets)
    blocks = np.concatenate([np.full(len(p["actions"]), p["block"], dtype=np.int16) for p in packets])
    tapes = np.concatenate([np.full(len(p["actions"]), p["tape"], dtype=np.int8) for p in packets])
    steps = np.concatenate([np.arange(len(p["actions"]), dtype=np.int16) for p in packets])
    _, data = transition_rows(packets)
    rows = dict(block=blocks, tape=tapes, step=steps, state=data["state"],
                action=data["action"], truth=data["next_winner"], support=np.zeros(n, dtype=np.int8))
    for mode in VISUAL_SOURCE:
        rows[mode + "_source"] = np.full(n, -1, dtype=np.int32)
        rows[mode + "_winner"] = np.full(n, -1, dtype=np.int8)
    for block in np.unique(blocks):
        train = [p for p in packets if p["block"] != block]
        test = [p for p in packets if p["block"] == block]
        train_rows, test_rows = np.flatnonzero(blocks != block), np.flatnonzero(blocks == block)
        origins, test_meta = transition_rows(test)
        groups = None
        for mode, bank in make_banks(train):
            if groups is None:
                groups = match_groups(bank, test_meta)
                for _, targets, history in groups:
                    rows["support"][test_rows[targets]] = 2 if history else 1
            query = transform(origins["sensor"], origins.get(VISUAL_SOURCE[mode]), bank)
            local = nearest(bank["features"], query, groups)
            served = local >= 0
            indices = test_rows[served]
            rows[mode + "_source"][indices] = train_rows[local[served]]
            rows[mode + "_winner"][indices] = bank["next_winner"][local[served]]
    return rows


def summarize(rows, draws=10000, seed=20261201):
    blocks, truth, support = (rows[k] for k in ("block", "truth", "support"))
    changed = rows["state"] // 17 != truth
    strata = dict(overall=np.ones(len(truth), dtype=bool), winner_changes=changed,
                  actual_DG4_entries=changed & (truth == 4))
    resets = np.unique(blocks)
    samples = np.random.default_rng(seed).integers(len(resets), size=(draws, len(resets)))
    result = {}
    for label, mask in strata.items():
        def counts(selected):
            served = selected & (support > 0)
            correct = {m: int(np.sum(served & (rows[m + "_winner"] == truth))) for m in VISUAL_SOURCE}
            n, s = int(selected.sum()), int(served.sum())
            return dict(total=n, served=s, unresolved=n-s, exact_history=int(np.sum(selected & (support == 2))),
                        correct=correct, accuracy_served={m: c/s if s else None for m,c in correct.items()},
                        correct_per_total={m: c/n if n else None for m,c in correct.items()})
        by_block = {int(b): counts(mask & (blocks == b)) for b in resets}
        served = np.array([v["served"] for v in by_block.values()])
        denom = served[samples].sum(1)
        available = denom > 0
        comparisons = {}
        for a,b in combinations(VISUAL_SOURCE, 2):
            diff = np.array([v["correct"][b] - v["correct"][a] for v in by_block.values()])
            values = diff[samples].sum(1)[available] / denom[available]
            comparisons[b + "_minus_" + a] = dict(
                difference=float(diff.sum()/served.sum()) if served.sum() else None,
                percentile_95=np.quantile(values,[.025,.975]).tolist() if len(values) else None,
                defined_draws=int(available.sum()))
        result[label] = dict(pooled=counts(mask), by_block=by_block, paired_accuracy_served=comparisons)
    return result


def run(calibration, out):
    from fit import load_tapes

    if digest(calibration / "release.sha256") != TAPE_RELEASE:
        raise ValueError("Unexpected calibration release")
    packets, hashes = load_tapes(calibration)
    if (hashlib.sha256("\n".join(hashes).encode()).hexdigest() != TAPE_LIST or
            [(p["block"], p["tape"], len(p["actions"])) for p in packets] !=
            [(b, t, 256) for b in range(32,48) for t in range(4)]):
        raise ValueError("Unexpected calibration tapes or row ordering")
    rows = evaluate(packets)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        np.savez_compressed(stage / "rows.npz", **rows)
        report = dict(purpose="Held-out one-step prediction diagnostic only",
                      calibration_release_sha256=TAPE_RELEASE, ordered_tape_list_sha256=TAPE_LIST,
                      tape_sha256={f'{p["block"]}_{p["tape"]}': h for p,h in zip(packets,hashes)},
                      predictor_sha256=digest(Path(__file__)),
                      scaling_and_rows_sha256=digest(Path(__file__).with_name("pack.py")),
                      rows_sha256=digest(stage / "rows.npz"),
                      source_index="zero-based row of rows.npz (block, tape, step); -1 if unresolved",
                      support_code={"0":"unresolved","1":"state and action","2":"state, previous state/action and action"},
                      splits="Four query tapes at each held-out block; scaling and retrieval fit to all other blocks",
                      bootstrap=dict(unit="held-out block", draws=10000, seed=20261201),
                      results=summarize(rows))
        (stage / "successor.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        for name in ("rows.npz","successor.json"):
            if (out/name).exists() and digest(stage/name) != digest(out/name):
                raise ValueError(f"Different diagnostic already exists at {out/name}")
        for name in ("rows.npz","successor.json"):
            (stage/name).replace(out/name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = run(args.calibration.resolve(),args.out)
    print(json.dumps({s: v["pooled"] for s,v in report["results"].items()}))
