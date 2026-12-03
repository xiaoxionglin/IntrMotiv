"""Measure physical pickups added or lost by an independently selected switch."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

GOALS = (0, 8, 12, 14)
START = ("reset_seed", "image_hash", "position", "rotation")
BINDING = ("checkpoint", "level", "release", "horizon", "frameskip")


def hit(trial):
    time = trial["first_hit"]
    assert (time is not None) == (trial["raw_scores"][:1] == [10])
    assert time is None or 1 <= time == trial["first_end"] <= 128
    return time is not None


def load(path):
    return json.loads(path.read_text())


def score(folder, archived):
    sustained = [load(archived / f"panel_member_{g}.json") for g in range(16)]
    blind = load(archived / "panel_blind_0.json")
    archived_hits = np.array([[hit(r) for r in d["rows"][48:]] for d in sustained])
    union = archived_hits.any(axis=0)
    blind_hits = np.array([hit(r) for r in blind["rows"][48:]])
    outcomes = {}
    dg_after_handoff = {}
    base = load(folder / "switch_0_0.json")
    for first in GOALS:
        diagonal = load(folder / f"switch_{first}_{first}.json")["rows"]
        assert [r["first_hit"] for r in diagonal[32:]] == [
            r["first_hit"] for r in sustained[first]["rows"][48:]
        ]
        for second in GOALS:
            data = load(folder / f"switch_{first}_{second}.json")
            assert all(data[k] == blind[k] for k in BINDING)
            assert (data["second_goal"], data["switch_after"]) == (second, 64)
            rows = data["rows"]
            assert [r["reset_seed"] for r in rows] == [*range(846000, 846032), *range(844000, 844048)]
            assert all(r["goal"] == first for r in rows)
            for i, row in enumerate(rows):
                assert row["prefix_actions_sha256"] == diagonal[i]["prefix_actions_sha256"]
                assert all(row[k] == base["rows"][i][k] for k in START)
                if i >= 32:
                    assert all(row[k] == blind["rows"][i + 16][k] for k in START)
            outcomes[first, second] = np.array([hit(r) for r in rows])
            eligible = []
            for row, control in zip(rows[32:], diagonal[32:]):
                switch_time, control_time = (r["dg_times"][second] for r in (row, control))
                before_handoff = switch_time is not None and switch_time < 64
                assert before_handoff == (control_time is not None and control_time < 64)
                if not before_handoff and (row["first_end"] is None or row["first_end"] > 64):
                    eligible.append((switch_time, control_time))
            dg_after_handoff[first, second] = dict(
                eligible=len(eligible), switched=sum(a is not None for a, _ in eligible),
                sustained=sum(b is not None for _, b in eligible),
            )
    switched = [pair for pair in product(GOALS, repeat=2) if pair[0] != pair[1]]
    selected = max(switched, key=lambda pair: outcomes[pair][:32].sum())
    confirm = outcomes[selected][32:]
    diagonal = outcomes[selected[0], selected[0]][32:]
    wins, losses = int((confirm & ~diagonal).sum()), int((diagonal & ~confirm).sum())
    return dict(
        pairs=[dict(first=a, second=b, selection=int(h[:32].sum()),
                    confirmation=int(h[32:].sum()), outside_union=int((h[32:] & ~union).sum()))
               for (a, b), h in outcomes.items()],
        selected=selected, selected_dg_after_handoff=dg_after_handoff[selected], matched_first=int(diagonal.sum()), blind=int(blind_hits.sum()),
        sustained_union=int(union.sum()), selected_outside_union=int((confirm & ~union).sum()),
        any_switch_outside_union=int((np.any([outcomes[p][32:] for p in switched], axis=0) & ~union).sum()),
        switch_only=wins, sustained_only=losses,
        paired_exact_p=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("archived", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.folder, args.archived), indent=2))
