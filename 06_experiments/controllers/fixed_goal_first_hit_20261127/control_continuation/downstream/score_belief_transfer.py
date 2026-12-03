"""Audit matched native transfer and summarize first-episode physical pickups."""
import argparse
import json
from pathlib import Path

import numpy as np

from belief_transfer import ARMS, HORIZON, TEST, TRAIN, blind_commands, reset_seeds, worker_releases
from experiment import Manager


def validate_trial(row):
    end = row["first_end"]
    hit = row["first_hit"]
    assert len(row["actions"]) == HORIZON and set(row["actions"]) <= set(range(5))
    assert len(row["trajectory"]) == len(row["winners"]) == len(row["graph_fallback"]) == (end or HORIZON)
    assert (end is None) == (not row["raw_scores"])
    assert end is None or 1 <= end <= HORIZON
    assert (hit is not None) == (row["raw_scores"][:1] == [10])
    assert hit is None or hit == end


def read_pair(folder, seed, mode, worker):
    pair = [json.loads((folder / f"{mode}_{arm}_{seed}.json").read_text()) for arm in ARMS]
    for field in ("checkpoint", "level", "inputs", "actor", "horizon", "frameskip"):
        assert pair[0][field] == pair[1][field]
    indices = [0, 1, TRAIN] if mode == "smoke" else range(TRAIN + TEST)
    manager = Manager(seed)
    blind = blind_commands(seed)
    resets = reset_seeds(seed)
    for arm, source in zip(ARMS, pair, strict=True):
        assert (source["arm"], source["seed"], source["horizon"], source["frameskip"]) == (arm, seed, HORIZON, 8)
        assert source["inputs"] == worker_releases(worker)
        for i, row in zip(indices, source["rows"], strict=True):
            validate_trial(row)
            training = i < TRAIN
            assert row["reset_seed"] == resets[i] and row["training"] == training
            expected = manager.choose(training) if arm == "manager" else blind[i]
            assert row["goal"] == expected
            if arm == "manager" and training:
                manager.update(expected, row["first_hit"] is not None)
        assert source["attempts"] == (manager.attempts.tolist() if arm == "manager" else [0]*16)
        assert source["hits"] == (manager.hits.tolist() if arm == "manager" else [0]*16)
    for a, b in zip(*(source["rows"] for source in pair), strict=True):
        assert all(a[k] == b[k] for k in ("reset_seed", "position", "rotation", "image_hash"))
        if a["goal"] == b["goal"]:
            assert a == b
    return pair


def summary(rows, targets):
    counts = np.bincount([r["goal"] for r in rows], minlength=16).tolist()
    hits = np.bincount([r["goal"] for r in rows if r["first_hit"] is not None], minlength=16).tolist()
    regions = np.asarray([targets[r["goal"]] for r in rows])
    entries = [np.any(np.linalg.norm(np.asarray(r["trajectory"]) - xy, axis=1) <= 200)
               for r, xy in zip(rows, regions, strict=True)]
    trace = np.concatenate([r["trajectory"] for r in rows])
    cells = np.rint(trace / 100).astype(int)
    return dict(trials=len(rows), decisions=HORIZON * len(rows), pickups=sum(hits),
                pickup_times=[r["first_hit"] for r in rows if r["first_hit"] is not None],
                commands=counts, pickups_by_command=hits, commanded_region_seen=int(sum(entries)),
                visited_cells=len(np.unique(cells, axis=0)),
                graph_fallbacks=sum(map(sum, (r["graph_fallback"] for r in rows))),
                initial_episode_decisions=len(trace))


def score(folder, panel, worker):
    targets = [entry["targets"][0]["position"] for entry in panel]
    summaries, pairs = [], []
    for seed in (1, 2, 3):
        data = read_pair(folder, seed, "result", worker)
        result = {arm: {phase: summary([r for r in source["rows"] if r["training"] == is_train], targets)
                        for phase, is_train in (("train", True), ("test", False))}
                  for arm, source in zip(ARMS, data, strict=True)}
        matched = np.array([[r["first_hit"] is not None for r in source["rows"][TRAIN:]]
                            for source in data], dtype=int)
        delta = matched[0] - matched[1]
        pairs.append(delta)
        summaries.append(dict(seed=seed, **result, manager_only=int(sum(delta == 1)),
                              blind_only=int(sum(delta == -1)), both=int(sum(matched.prod(axis=0)))))
    delta = np.stack(pairs)
    rng = np.random.default_rng(20261203)
    bootstrap = rng.integers(TEST, size=(len(delta), 10000, TEST))
    samples = np.take_along_axis(delta[:, None, :], bootstrap, axis=2).mean(axis=(0, 2))
    return dict(worker=worker, per_seed=summaries, test_each=int(delta.size),
                manager_pickups=sum(s["manager"]["test"]["pickups"] for s in summaries),
                blind_pickups=sum(s["blind"]["test"]["pickups"] for s in summaries),
                manager_only=int((delta == 1).sum()), blind_only=int((delta == -1).sum()),
                both=sum(s["both"] for s in summaries), difference=float(delta.mean()),
                conditional_paired_bootstrap_95=np.quantile(samples, [.025, .975]).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", choices=("endpoint", "whole-cell"), required=True)
    args = parser.parse_args()
    if args.smoke:
        pair = read_pair(args.folder, 1, "smoke", args.worker)
        print(json.dumps({"worker": args.worker, "paired_smoke_resets": len(pair[0]["rows"]), "decisions_per_arm": 3 * HORIZON,
                          "checkpoint": pair[0]["checkpoint"], "level": pair[0]["level"]}))
    else:
        print(json.dumps(score(args.folder, json.loads(args.panel.read_text()), args.worker), indent=2))
