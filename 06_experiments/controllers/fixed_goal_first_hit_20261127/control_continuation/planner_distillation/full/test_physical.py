"""Small independent field atlas tests for the distilled student's named panels."""

import json

import numpy as np
import pytest

from physical import analyze_student, score


def atlas_files(directory):
    labels = np.zeros((3, 2, 2, 16), dtype=int)
    labels[:, 1, 1, :] = 1
    archive = directory / "fields.npz"
    np.savez(
        archive,
        occupancy=np.ones((2, 2)),
        post_inhibition_field_component_labels=labels,
    )
    audit = directory / "field-audit.json"
    audit.write_text(
        json.dumps(
            dict(
                all_recorded_checks_passed=True,
                mapping_contract=dict(
                    shape=[2, 2, 16],
                    existing_component_masks=dict(threshold_fractions=[0.3, 0.5, 0.7]),
                    world_bounds=dict(x=[0, 2], y=[0, 2]),
                ),
                artifacts=dict(
                    checkpoint=dict(sha256="fixture"),
                    common_panel_fields=dict(sha256=score.file_hash(archive)),
                ),
            )
        )
    )
    return audit, archive


def rows(source, repeat, issued):
    result = {}
    for goal in range(16):
        row = dict(
            source=source,
            repeat=repeat,
            command=goal,
            target=goal,
            policy="distilled",
            cohort="fresh",
            issued=issued,
            commanded=True,
        )
        if issued:
            elapsed = int(goal != source)
            trace = []
            for t, winner in enumerate([source, goal] if elapsed else [source]):
                trace.append(
                    dict(
                        elapsed=t,
                        remaining=256 - t,
                        action=1 if t < elapsed else None,
                        position=[0.5, 0.5, 0.0],
                        rotation=[0.0, 30.0 * t, 0.0],
                        dg=[float(g == winner) for g in range(16)],
                        winner=[winner],
                        exclusive=[winner],
                    )
                )
            row.update(
                prefix_seed=100 + repeat,
                prefix_actions=[2],
                elapsed=elapsed,
                hit_time=elapsed,
                hit=True,
                horizon=256,
                physical_done=False,
                trajectory_end_observed=True,
                trajectory=trace,
                executed_actions=[1] * elapsed,
            )
        result[source, repeat, goal] = row
    return result


def test_named_panel_includes_explicitly_missing_histories_and_pure_turns(tmp_path):
    inputs = rows(0, 0, True) | rows(1, 0, False)
    panels = {"all": [(0, 0), (1, 0)], "pilot_seed_disjoint": []}
    result = analyze_student(inputs, "fresh", panels, *atlas_files(tmp_path), "fixture")
    full = result["panels"]["all"]["all_noninitial"]
    assert (
        full["own"]["counts"]["declared"] == 30
        and full["own"]["counts"]["unissued"] == 15
    )
    assert full["winner_motion"]["whole_yaw_only"] == 15
    assert full["approach"]["observed_mean"] == 0 and full["approach"]["missing"] == 210
    bounds = full["footprint_order"]["first"]["atlas_uncertainty"]
    assert (bounds["mean_lower_bound"], bounds["mean_upper_bound"]) == (-0.5, 0.5)
    assert result["panels"]["all"]["initial_winner"]["counts"]["declared"] == 2
    assert (
        result["panels"]["pilot_seed_disjoint"]["all_noninitial"]["approach"][
            "observed_mean"
        ]
        is None
    )


def test_omitted_command_and_wrong_checkpoint_are_rejected(tmp_path):
    audit, archive = atlas_files(tmp_path)
    inputs = rows(0, 0, False)
    del inputs[(0, 0, 1)]
    with pytest.raises(ValueError, match="Missing physical command"):
        analyze_student(inputs, "fresh", {"all": [(0, 0)]}, audit, archive, "fixture")
    with pytest.raises(ValueError, match="certified donor"):
        analyze_student(inputs, "fresh", {"all": [(0, 0)]}, audit, archive, "different")
