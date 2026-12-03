import json

import pytest

from relative_prospective import CONTINGENT_RELEASE, HORIZON, RELEASE, SEEDS, binding, score
from score_route_order import digest


def write_packet(root, release, goal, seed, rows):
    folder = root / release / f"{goal}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "paths.json"
    path.write_text(json.dumps(rows))
    (folder / "receipt.json").write_text(json.dumps(dict(binding=binding(root, goal, seed, release),
                                                         files={"paths.json": digest(path)})))


def test_contingent_score_requires_the_authenticated_original_baseline(tmp_path):
    panel = [dict(goal=i, targets=[dict(position=[500 + 1000 * i + 500 * j, 0]) for j in (0, 1)])
             for i in range(16)]
    (tmp_path / "physical_panel.json").write_text(json.dumps(panel))
    for release in (RELEASE, CONTINGENT_RELEASE):
        (tmp_path / f"{release}.sha256").write_text(release)
    for seed in SEEDS:
        for goal in range(len(panel)):
            prior = [dict(mode="union_visual", choice=choice, start=str(seed), changes=0,
                          actions=[0] * HORIZON, position=[[0, 0]] * (HORIZON + 1)) for choice in (0, 1)]
            repeat = [dict(row, mode="repeat_visual") for row in prior]
            contingent = [dict(row, mode="contingent_visual", certificates=[]) for row in prior]
            if goal == 0:
                target = panel[goal]["targets"][0]["position"]
                contingent[0].update(changes=1, actions=[1] + [0] * (HORIZON - 1),
                                     position=[[0, 0]] + [target] * HORIZON,
                                     certificates=[dict(step=0, incumbent=0, selected=1, lower=.6, upper=.4)])
            write_packet(tmp_path, RELEASE, goal, seed, prior + repeat)
            write_packet(tmp_path, CONTINGENT_RELEASE, goal, seed, prior + contingent)

    outcome = score(tmp_path, contingent=True)
    assert outcome["pooled"]["union_visual"]["own_arrival"] == 0
    assert outcome["pooled"]["contingent_visual"]["own_arrival"] == len(SEEDS)
    assert outcome["paired"]["own_arrival_gained"] == len(SEEDS)
    assert outcome["blind_draws_per_query"] == 32
    assert sum(row["certificates_before_arrival"] for row in outcome["by_seed"].values()) == len(SEEDS)

    target = tmp_path / CONTINGENT_RELEASE / f"0_{SEEDS[0]}" / "paths.json"
    tampered = json.loads(target.read_text())
    tampered[0]["changes"] = 1
    write_packet(tmp_path, CONTINGENT_RELEASE, 0, SEEDS[0], tampered)
    with pytest.raises(AssertionError):
        score(tmp_path, contingent=True)
