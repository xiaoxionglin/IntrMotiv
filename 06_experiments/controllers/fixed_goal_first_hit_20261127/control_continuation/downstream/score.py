"""Audit matched budgets, previously unseen resets, and the raw pickup endpoint."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest


def score(folder):
    pooled = []
    summaries = []
    for seed in (1, 2, 3):
        data = [json.loads((folder / f"result_{arm}_{seed}.json").read_text()) for arm in ("member", "blind")]
        for field in ("checkpoint", "level", "release", "horizon", "frameskip"):
            assert data[0][field] == data[1][field]
        eval_hits = []
        for arm, d in zip(("member", "blind"), data):
            assert (d["mode"], d["seed"], d["horizon"], d["frameskip"]) == (arm, seed, 128, 8)
            rows = d["rows"]
            assert len({r["reset_seed"] for r in rows}) == len(rows) == 96
            assert [r["training"] for r in rows] == [True]*64 + [False]*32
            assert all((r["first_hit"] is not None) == (r["raw_scores"][:1] == [10]) for r in rows)
            trained = np.bincount([r["goal"] for r in rows[:64]], minlength=16)
            successes = np.bincount([r["goal"] for r in rows[:64] if r["first_hit"] is not None], minlength=16)
            assert np.array_equal(trained, d["attempts"]) and np.array_equal(successes, d["hits"])
            posterior = (1 + successes) / (2 + trained)
            assert all(posterior[r["goal"]] == posterior.max() for r in rows[64:])
            eval_hits.append(np.array([r["first_hit"] is not None for r in rows[64:]]))
        for a,b in zip(data[0]["rows"], data[1]["rows"]):
            assert all(a[k] == b[k] for k in ("reset_seed", "position", "rotation", "image_hash"))
        member, blind = eval_hits
        delta = member.astype(int) - blind
        pooled.extend(delta.tolist())
        summaries.append(dict(seed=seed, member=int(member.sum()), blind=int(blind.sum()),
                              member_only=int((delta==1).sum()), blind_only=int((delta==-1).sum()),
                              train_hits=[sum(d["hits"]) for d in data],
                              selected=[sorted({r["goal"] for r in d["rows"][64:]}) for d in data]))
    wins, losses = pooled.count(1), pooled.count(-1)
    # Conditional on the three fitted policy pairs and their independent reset draws.
    p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
    return dict(per_seed=summaries, paired_difference=float(np.mean(pooled)),
                member_only=wins, blind_only=losses, paired_exact_p=float(p))


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), indent=2))
