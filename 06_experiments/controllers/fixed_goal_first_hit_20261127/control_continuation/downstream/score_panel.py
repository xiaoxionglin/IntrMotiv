"""Audit the entire paired command panel and score the preselected request."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest


def load_panel(folder):
    blind = json.loads((folder / "panel_blind_0.json").read_text())
    rows = []
    for mode, goal in [("blind", 0), *(("member", g) for g in range(16))]:
        record = json.loads((folder / f"panel_{mode}_{goal}.json").read_text())
        assert record["mode"] == mode
        for key in ("checkpoint", "level", "release", "horizon", "frameskip"):
            assert record[key] == blind[key]
        trials = record["rows"]
        assert len(trials) == 96
        assert [r["reset_seed"] for r in trials] == [*range(843000, 843048), *range(844000, 844048)]
        assert [r["training"] for r in trials] == [True] * 48 + [False] * 48
        for trial, reference in zip(trials, blind["rows"]):
            assert all(trial[key] == reference[key] for key in ("image_hash", "position", "rotation"))
            assert trial["goal"] == goal
            assert (trial["first_hit"] is not None) == (trial["raw_scores"][:1] == [10])
            if trial["first_hit"] is not None:
                assert 1 <= trial["first_hit"] == trial["first_end"] <= 128
        rows.append(trials)
    return rows


def score(folder):
    rows = load_panel(folder)
    hits = np.array([[r["first_hit"] is not None for r in trials] for trials in rows], dtype=bool)
    selected = int(hits[1:, :48].sum(axis=1).argmax())
    delta = hits[1 + selected, 48:].astype(int) - hits[0, 48:]
    wins, losses = int((delta == 1).sum()), int((delta == -1).sum())
    supports = [
        sum(r["first_hit"] is not None and r["dg_times"][g] is not None for r in rows[1 + g][48:])
        for g in range(16)
    ]
    # Match the landmark endpoint on the same initial episodes. Exclude
    # initially satisfied requests in both arms using their common reset.
    dg_advantage = []
    for g in range(16):
        paired = [(a["dg_times"][g], b["dg_times"][g])
                  for a, b in zip(rows[g + 1][48:], rows[0][48:])]
        assert all((a == 0) == (b == 0) for a, b in paired)
        eligible = [(a, b) for a, b in paired if a != 0]
        dg_advantage.append(dict(eligible=len(eligible),
                                 member=sum(a is not None for a, _ in eligible),
                                 blind=sum(b is not None for _, b in eligible)))
    return dict(selection=hits[1:, :48].sum(axis=1).tolist(),
                confirmation=hits[1:, 48:].sum(axis=1).tolist(),
                requested_DG_before_pickup=supports, matched_DG_encounters=dg_advantage, selected=selected,
                blind=[int(hits[0, :48].sum()), int(hits[0, 48:].sum())],
                union=[int(panel.any(axis=0).sum()) for panel in (hits[1:, :48], hits[1:, 48:])],
                command_only=wins, blind_only=losses,
                paired_exact_p=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0)


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), indent=2))
