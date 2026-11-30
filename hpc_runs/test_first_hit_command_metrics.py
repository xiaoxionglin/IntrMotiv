"""Independent finite-panel checks on paired decision time and FIRST ordering."""

import pytest
from hpc_runs.first_hit_control.command_metrics import restricted_time, summarize
from hpc_runs.test_first_hit_aggregate_evaluation import artificial_rows


def test_time_identification_with_unknown_terminal_and_missing_command():
    assert restricted_time(None, 8) == (1, 8)
    assert restricted_time({"issued": True, "hit": False, "censored": True, "elapsed": 3}, 8) == (3, 8)
    assert restricted_time({"issued": True, "hit": False, "censored": False, "elapsed": 8}, 8) == (8, 8)


def test_selective_route_improves_time_and_order_at_equal_arrival():
    rows = [r for source in range(4) for r in artificial_rows(source, selective_candidate=True)]
    result = summarize(rows, goals=list(range(4)), sources=list(range(4)), repeats=1,
                       issued_targets=list(range(4)), horizon=3, bootstrap_replicates=30)
    for r in result.values():
        assert r["confirmed_arrival_times"]["source"]["count"] == 3
        assert r["confirmed_arrival_times"]["first_hit"]["count"] == 3
        assert r["candidate_minus_source_restricted_time"]["point_estimate_if_fully_identified"] == -1
        assert r["candidate_minus_source_FIRST"]["point_estimate_if_fully_identified"] == 1
    with pytest.raises(ValueError, match="declared evaluation panel"):
        summarize(rows[:-1], goals=list(range(4)), sources=list(range(4)), repeats=1,
                  issued_targets=list(range(4)), horizon=3)
