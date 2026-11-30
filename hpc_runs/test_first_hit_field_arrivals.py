from copy import deepcopy

import numpy as np
import pytest

from hpc_runs.first_hit_control.field_arrivals import classify_path, locate_event
from hpc_runs.intrmotiv_study.spatial_contract import SpatialBounds
from hpc_runs.test_first_hit_trace_analysis import row_for


def field():
    components = np.zeros((2, 2, 3), dtype=int)
    components[1, 0, 1] = 4
    return dict(bounds=SpatialBounds(0, 2, 0, 2), occupancy=np.array([[1, 0], [1, 1]]),
                components=components)


def test_incidental_event_uses_first_winner_pose_before_command_stop():
    row = row_for([0, 1, 1, 2], positions=[[0, 0, 0], [2, .5, 0], [0, 1.5, 0], [3, 3, 0]])
    events = list(classify_path(row, 3, field()))
    assert [e["observed_time"] for e in events] == [0, 1, 3]
    assert [(e["field_status"], e["component"]) for e in events] == [
        ("outside_half_peak", None), ("mapped_component", 4), ("out_of_bounds", None)]
    assert not events[1]["own_goal"] and events[2]["own_goal"]
    assert locate_event(np.array([0, 2, 0]), 0, field()) == ("unmapped_bin", None)
    bad = deepcopy(row)
    bad["trajectory"][1]["winner"] = []
    with pytest.raises(ValueError, match="detector events"):
        list(classify_path(bad, 3, field()))


def test_competing_stop_deadline_terminal_and_missing_outcomes():
    for row, expected in [(row_for([0, 2]), "absent_before_command_stop"),
                          (row_for([0], done=True), "terminal_unknown"),
                          (row_for([0] * 9), "absent_by_deadline")]:
        assert list(classify_path(row, 3, field()))[1]["outcome"] == expected
    row.update(issued=False, missing_reason="no_history")
    events = list(classify_path(row, 3, field()))
    assert all(e["outcome"] == "unissued" and e["missing_reason"] == "no_history" for e in events)


def test_complete_aggregate_retains_unissued_histories_and_unassessed_commands(tmp_path):
    import csv
    import json
    from hpc_runs.first_hit_control.aggregate_evaluation import file_hash
    from hpc_runs.first_hit_control.field_arrivals import analyze

    npz = tmp_path / "field.npz"
    np.savez(npz, occupancy=np.ones((2, 2)),
             post_inhibition_field_component_labels=np.zeros((3, 2, 2, 3), int))
    audit = tmp_path / "field.json"
    audit.write_text(json.dumps(dict(all_recorded_checks_passed=True,
        artifacts=dict(common_panel_fields=dict(sha256=file_hash(npz)),
                       checkpoint=dict(sha256="cp"), source_config=dict(sha256="cfg")),
        mapping_contract=dict(shape=[2, 2, 3], world_bounds=dict(x=[0, 2], y=[0, 2]),
                              existing_component_masks=dict(threshold_fractions=[.3, .5, .7])))))
    paths = []
    for policy in ("source", "first_hit"):
        for source in range(3):
            for goal in (0, 2):
                if source == 0:
                    row = row_for([0] if goal == 0 else [0, 1, 2], command=goal)
                    row["policy"] = policy
                else:
                    row = dict(issued=False, commanded=True, source=source, command=goal,
                               repeat=0, policy=policy, initially_at_command=source == goal,
                               missing_reason="start_not_discovered")
                paths.append(row)
    trials = tmp_path / "trials.jsonl"
    trials.write_text("".join(json.dumps(row) + "\n" for row in paths))
    aggregate = tmp_path / "aggregate.json"
    aggregate.write_text(json.dumps(dict(schema="intrmotiv/first-hit-evaluation-aggregate/v1",
        status="validated_completed_shards", input_receipts=[dict(directory=str(tmp_path),
        trials_sha256=file_hash(trials))], identities=dict(source_checkpoint_sha256="cp",
        source_config_sha256="cfg", goal_vocabulary=[0, 1, 2], observed_targets=[0, 2],
        config=dict(repeats=1)))))
    output = tmp_path / "results"
    result = analyze(aggregate, audit, npz, output)
    assert result["declared_paths"] == 12 and result["unassessed_commands"] == [1]
    assert result["path_goal_outcomes"]["unissued"] == 24
    with (output / "first_events.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 36
