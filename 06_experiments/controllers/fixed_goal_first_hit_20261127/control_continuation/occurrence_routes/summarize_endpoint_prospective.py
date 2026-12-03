"""Summarize fresh-start control contrasts, keeping each reset as a unit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from endpoint_prospective import CONFIRMATION_SEEDS


def contrasts(report):
    count = report["commands_per_reset"]
    rows = report["by_seed"]
    assert sorted(map(int, rows)) == list(CONFIRMATION_SEEDS)
    assert report["packets"] == len(rows) * count // 2
    assert len({row["start_sha256"] for row in rows.values()}) == len(rows)
    names = ("eligible", "own_arrival", "own_first", "swapped_arrival", "swapped_first",
             "blind_arrival", "blind_first", "blind_draws")
    x = np.asarray([[rows[str(seed)][name] for name in names] for seed in CONFIRMATION_SEEDS])
    total = x.sum(axis=0)
    assert list(total) == [report["pooled"][name] for name in names]
    assert np.array_equal(x[:, 0] * count, x[:, -1])
    rng = np.random.default_rng(20261203)
    bootstrap = x[rng.integers(len(x), size=(10000, len(x)))].sum(axis=1)
    result = {}
    for measure, own, swapped, blind in (("arrival", 1, 3, 5), ("first", 2, 4, 6)):
        for comparison, column, factor in (("swapped", swapped, 1), ("blind", blind, count)):
            per_seed = (x[:, own] - x[:, column] / factor) / x[:, 0]
            samples = (bootstrap[:, own] - bootstrap[:, column] / factor) / bootstrap[:, 0]
            result[f"{measure}_vs_{comparison}"] = dict(
                lift=float((total[own] - total[column] / factor) / total[0]),
                bootstrap_95=np.quantile(samples, [.025, .975]).tolist(),
                by_seed=dict(zip(CONFIRMATION_SEEDS, per_seed.tolist(), strict=True)),
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    args = parser.parse_args()
    raw = args.aggregate.read_bytes()
    report = json.loads(raw)
    report["contrasts"] = contrasts(report)
    report["output_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(report, indent=2))
