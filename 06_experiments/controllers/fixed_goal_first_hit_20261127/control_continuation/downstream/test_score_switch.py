"""Test switched-pair selection and arrival outside the complete sustained union."""
import json

from score_switch import GOALS, score


def test_switch_selection_and_recovery(tmp_path):
    binding = dict(checkpoint="actor", level="map", release="worker", horizon=128, frameskip=8)

    def trial(seed, goal, time, picked_up):
        times = [None] * 16
        times[goal] = time
        return dict(reset_seed=seed, image_hash=str(seed), rotation=[0], position=[seed],
                    goal=goal, first_hit=120 if picked_up else None,
                    first_end=120 if picked_up else None, raw_scores=[10] if picked_up else [],
                    dg_times=times, prefix_actions_sha256=str(goal))

    archived = tmp_path / "archived"
    archived.mkdir()
    cohort = [*range(843000, 843048), *range(844000, 844048)]
    for goal in range(16):
        rows = [trial(seed, goal, 2, goal == 0 and seed == 844000) for seed in cohort]
        (archived / f"panel_member_{goal}.json").write_text(json.dumps(dict(binding, rows=rows)))
    (archived / "panel_blind_0.json").write_text(json.dumps(dict(binding, rows=rows)))
    for first in GOALS:
        for second in GOALS:
            rows = []
            for seed in [*range(846000, 846032), *range(844000, 844048)]:
                picked_up = ((first, second, seed) in {(0, 0, 844000), (0, 8, 846000),
                                                       (0, 8, 844001), (14, 8, 844002)})
                rows.append(trial(seed, first, 2, picked_up))
            path = tmp_path / f"switch_{first}_{second}.json"
            path.write_text(json.dumps(dict(binding, rows=rows, second_goal=second, switch_after=64)))
    result = score(tmp_path, archived)
    assert result["selected"] == (0, 8)
    assert result["selected_outside_union"] == 1
    assert result["any_switch_outside_union"] == 2
    assert (result["switch_only"], result["sustained_only"]) == (1, 1)
