"""Check that the command selector never uses confirmation pickups."""
import json

from score_panel import score


def test_selection_and_union_use_disjoint_cohorts(tmp_path):
    for mode, goal in [("blind", 0), *(("member", g) for g in range(16))]:
        trials = []
        for i in range(96):
            hit = (mode, goal, i) in {("member", 4, 0), ("member", 4, 48),
                                      ("member", 11, 48), ("member", 11, 49),
                                      ("blind", 0, 49)}
            times = [None] * 16
            times[goal] = 4
            trials.append(dict(
                reset_seed=(843000 + i if i < 48 else 844000 + i - 48), training=i < 48,
                image_hash=str(i), position=[i], rotation=[0], goal=goal,
                raw_scores=[10] if hit else [], first_hit=8 if hit else None,
                first_end=8 if hit else None, dg_times=times,
            ))
        record = dict(mode=mode, checkpoint="actor", level="map", release="worker",
                      horizon=128, frameskip=8, rows=trials)
        (tmp_path / f"panel_{mode}_{goal}.json").write_text(json.dumps(record))
    summary = score(tmp_path)
    assert summary["selected"] == 4
    assert summary["confirmation"][11] == 2
    assert summary["union"] == [1, 2]
    assert (summary["command_only"], summary["blind_only"]) == (1, 1)
