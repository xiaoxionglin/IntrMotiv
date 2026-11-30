"""Checks specific to a pose-changing goal interface and receipt-bound command rows."""

import json

import numpy as np
import pytest

from hpc_runs.first_hit_control.physical_crossings import Atlas
from hpc_runs.intrmotiv_study.spatial_contract import SpatialBounds
from hpc_runs.test_first_hit_trace_analysis import row_for

from score import (
    FootprintDistances,
    compact_path,
    file_hash,
    movement,
    paired,
    verify_packet,
)


def test_yaw_wrap_and_return_walk():
    xy = np.array([[0.5, 0.5], [0.5, 0.5]])
    assert movement(xy, np.array([180.0, -180.0]))["whole_pose_static"]
    assert movement(xy, np.array([179.0, -179.0]))["whole_yaw_only"]
    xy = np.array([[0.5, 0.5], [1.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    result = movement(xy, np.array([179.0, 179.0, 179.0, -179.0]))
    assert result["max_xy_excursion"] == 1 and result["last_step_yaw_only"]
    assert result["any_xy_translation"] and not result["whole_yaw_only"]


def test_shorter_common_window_and_absorbing_winner_pose():
    field = np.zeros((3, 3, 3), int)
    field[0, 0, 0] = field[1, 2, 1] = field[2, 1, 2] = 1
    atlas = Atlas(
        dict(
            bounds=SpatialBounds(0, 3, 0, 3),
            occupancy=np.ones((3, 3)),
            components=field,
        )
    )
    distances = FootprintDistances(atlas)

    def path(goal, xy):
        winner = [0] + [None] * (len(xy) - 2) + [goal]
        row = row_for(winner, command=goal, positions=[[x, y, 0.0] for x, y in xy])
        row.update(prefix_seed=77, prefix_actions=[2])
        return compact_path(row, atlas, distances)

    own = path(1, [(0.5, 0.5), (0.5, 0.5), (1.5, 2.5)])
    other = path(2, [(0.5, 0.5), (0.5, 0.5)])
    result = paired(own, other, 0, 1, 2)
    assert own["visits"][1] == {1: 2}
    assert result["limit"] == 1 and result["distance_difference"] == 0.0
    assert result["lower"] == result["upper"] == 0
    np.testing.assert_allclose(own["approach"][1], [np.sqrt(2.5), np.sqrt(2.5), 0])


def test_missing_target_and_tampered_receipt(tmp_path):
    result = paired(None, None, 0, 1, 2)
    assert result["missing"] and result["lower"] == -1 and result["upper"] == 1
    assert result["distance_difference"] is None
    f = tmp_path / "trials.jsonl"
    f.write_text("{}\n")
    (tmp_path / "receipt.json").write_text(
        json.dumps(dict(binding=["trial"], files={f.name: file_hash(f)}))
    )
    verify_packet(tmp_path, ["trial"], f.name)
    f.write_text("{ }\n")
    with pytest.raises(ValueError, match="Packet binding"):
        verify_packet(tmp_path, ["trial"], f.name)
