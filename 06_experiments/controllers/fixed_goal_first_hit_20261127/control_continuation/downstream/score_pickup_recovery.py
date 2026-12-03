"""Reconstruct the physical pickup endpoint after a late native abort.

The signed trajectory scorer remains authoritative for all start and trace checks.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from belief_transfer import TRAIN, TEST, reset_seeds
from experiment import Manager
from score_belief_transfer import read_pair, validate_trial


def pickup_stream(path, *, aborted=False):
    log = path.read_text()
    trials = re.split(r"level openfield_map2_fixed_loc3 task id 0", log)[1:]
    if aborted:
        assert "buffer overflow detected" in trials.pop()
    outcomes = []
    for trial in trials:
        episodes = re.split(r"Map number:\s*3\b", trial)
        assert len(episodes) >= 2 and "api:pickup" not in episodes[0]
        outcomes.append(bool(re.search(r"api:pickup:\s+10\b", episodes[1])))
    for count, hits in re.findall(r"(\d+) resets; (\d+) initial pickups", log):
        assert int(count) <= len(outcomes) and sum(outcomes[:int(count)]) == int(hits)
    return outcomes


def run(folder, *, include_tails=False):
    def read(name):
        return json.loads((folder / f"{name}.json").read_text())

    def log(job):
        path, = (folder / "slurm").glob(f"*_{job}.out")
        return path

    preserved = [("result_blind_1", 8994958), ("result_blind_2", 8994960), ("result_manager_3", 8994961)]
    preserved.extend((f"result_blind_3_{start}_{start+24}", job)
                     for start, job in zip(range(0, 192, 24), range(8995736, 8995744), strict=True))
    validated_log_trials = 0
    for artifact, job in preserved:
        rows = read(artifact)["rows"]
        assert pickup_stream(log(job)) == [r["first_hit"] is not None for r in rows]
        validated_log_trials += len(rows)

    recovered = []
    for seed, job in ((1, 8994957), (2, 8994959)):
        outcomes = pickup_stream(log(job), aborted=True)
        assert TRAIN <= len(outcomes) < TRAIN + TEST
        manager = Manager(seed)
        for hit in outcomes[:TRAIN]:
            manager.update(manager.choose(True), hit)
        posterior = (1 + manager.hits) / (2 + manager.attempts)
        goal, = np.flatnonzero(posterior == posterior.max()).tolist()
        partial = outcomes[TRAIN:]
        blind = read(f"result_blind_{seed}")
        matched = [r["first_hit"] is not None for r in blind["rows"][TRAIN:len(outcomes)]]
        report = dict(seed=seed, job=job, goal=goal, start=len(outcomes), stop=TRAIN+TEST,
                      training_pickups=sum(outcomes[:TRAIN]), prefix=partial, blind_prefix=matched)
        if include_tails:
            tail = read(f"result_fixed_{seed}_{len(outcomes)}_{TRAIN+TEST}")
            for field in ("checkpoint", "level", "inputs", "actor", "horizon", "frameskip"):
                assert tail[field] == blind[field]
            assert tail["arm"] == "fixed" and tail["seed"] == seed
            test = partial.copy()
            for a, b, reset in zip(tail["rows"], blind["rows"][len(outcomes):],
                                    reset_seeds(seed)[len(outcomes):], strict=True):
                validate_trial(a)
                assert a["goal"] == goal and a["reset_seed"] == reset and not a["training"]
                assert all(a[k] == b[k] for k in ("reset_seed", "position", "rotation", "image_hash"))
                if a["goal"] == b["goal"]:
                    assert a == b
                test.append(a["first_hit"] is not None)
            report.update(manager_test=test,
                          blind_test=[row["first_hit"] is not None for row in blind["rows"][TRAIN:]])
        recovered.append(report)

    pair = read_pair(folder, 3, "result", "endpoint")
    return dict(validated_log_trials=validated_log_trials,
                recovered=recovered,
                seed3=[dict(arm=a["arm"], test=[r["first_hit"] is not None for r in a["rows"][TRAIN:]])
                       for a in pair])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--include-tails", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.folder, include_tails=args.include_tails), indent=2))
