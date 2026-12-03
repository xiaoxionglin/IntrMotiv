import pytest

from score_stochastic_contingency import experiment


def test_stochastic_cue_keeps_bounds_above_attained_control():
    report = experiment()
    for reliability, goals in report.items():
        for rows in goals.values():
            assert all(row["attained"] <= row["optimistic"] + 1e-12 for row in rows)
            assert [row["optimistic"] for row in rows] == sorted(
                (row["optimistic"] for row in rows), reverse=True)
            assert rows[-1]["attained"] == pytest.approx(rows[-1]["optimistic"])
            assert rows[-1]["attained"] == pytest.approx(2 * float(reliability) / 3)
