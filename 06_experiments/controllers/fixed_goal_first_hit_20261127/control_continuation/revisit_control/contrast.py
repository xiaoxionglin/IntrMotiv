"""Resample complete paired start panels to quantify within-donor uncertainty."""
from pathlib import Path
import numpy as np
from score import run


def paired_interval(scores, own, other, seed=20261201, samples=20000):
    a = scores[own]["by_start"]
    b = scores[other]["by_start"]
    if set(a) != set(b):
        raise ValueError("Both controllers must have complete matched start panels")
    starts = sorted(a)
    def values(row):
        return [100 * row["hits"] / row["requests"], row["mean_time_with_misses"],
                100 * row["order_bounds"][0], 100 * row["order_bounds"][1]]
    deltas = np.array([np.subtract(values(a[i]), values(b[i])) for i in starts])
    rng = np.random.default_rng(seed)
    panels = rng.integers(len(starts), size=(samples,len(starts)))
    intervals = np.quantile(deltas[panels].mean(axis=1), [.025,.975], axis=0)
    return dict(zip(("arrival_pp","decisions","order_lower_pp","order_upper_pp"),
                    [dict(delta=float(d),interval=list(ci)) for d,ci in zip(deltas.mean(0),intervals.T)]))


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("packet",type=Path)
    parser.add_argument("own")
    parser.add_argument("other")
    parser.add_argument("blocks",type=int,nargs="+")
    args = parser.parse_args()
    print(json.dumps(paired_interval(run([args.packet],args.blocks),args.own,args.other), indent=2))
