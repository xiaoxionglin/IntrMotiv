import pytest

from score_contingency_misspecification import experiment


def test_nominal_certificate_can_fail_under_cue_or_motion_shift():
    result = experiment()
    assert result["nominated"] == "inspect"
    assert result["predicted"] == pytest.approx(.6)
    for row in result["shifts"]:
        assert row["nominated"] == pytest.approx(2 * row["reliability"] * (1 - row["blockage"]) / 3)
        assert row["incumbent"] == pytest.approx(1 / 3)
    assert result["guarded"]["clean"]["override"]
    assert not result["guarded"]["cue_shift"]["override"]
    assert not result["guarded"]["contact_shift"]["override"]
