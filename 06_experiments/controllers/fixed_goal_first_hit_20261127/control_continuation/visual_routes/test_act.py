"""Verify that the live C05 actor reads the same channels as an exploration tape."""
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch


HERE = Path(__file__).resolve().parent


@pytest.fixture
def acting(monkeypatch):
    for folder in ("route_memory", "ordered_routes", "visual_routes"):
        monkeypatch.syspath_prepend(str(HERE.parent / folder))
    for module in ("pack", "order", "policy", "expanded"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    # expanded.py imports its staged native runner, unused in this unit test.
    monkeypatch.setitem(sys.modules, "native", SimpleNamespace())
    return runpy.run_path(str(HERE / "act.py"))


@pytest.mark.parametrize("source", ["bypass", "rectified", "raw"])
def test_current_observation_reproduces_offline_origin_for_every_command(acting, source):
    from pack import make_banks

    logits = -np.arange(1, 49, dtype=np.float32).reshape(3, 16)
    logits[:, 3] = [3., 1., 2.]
    post = np.maximum(0, logits)
    sensor = np.arange(39, dtype=np.float32).reshape(3, 13)
    tape = dict(actions=np.array([1, 2]), winner=np.array([3, 3, 3]),
                state=np.array([65, 65, 65]), unknown_terminal=False,
                sensor=sensor, post=post, logits=logits)
    bank = dict(make_banks([tape]))[source]
    weights = np.zeros((289, 16), dtype=int)
    report = dict(layout=dict(goal_start=1149, goals=16), expanded=71, actions=5)
    queries = [acting["load_routes"](mode, bank, weights, report)[1] for mode in (source, "blind")]
    core = np.zeros((1, 1165), dtype=np.float32)
    projection = SimpleNamespace()
    actor = SimpleNamespace(encoder=SimpleNamespace(DG_projection=projection))
    for step in (0, 1):
        projection.last_pre_threshold_logits = torch.from_numpy(logits[step:step + 1])
        core[0, :1136:71] = post[step]
        core[0, 1136:1149] = sensor[step]
        for requested_goal in (3, 11):
            core[0, 1149:] = np.eye(16)[requested_goal]
            for query in queries:
                # The bypass and rectified arms have no dependency on the raw head.
                feature = query(core, actor if source == "raw" else None)
                np.testing.assert_array_equal(feature, bank["features"][step])


@pytest.mark.parametrize("source", ["bypass", "rectified", "raw"])
def test_blind_fallback_ignores_external_goal(acting, source):
    bank = dict(mode=source, features=np.zeros((1, 1)), state=[0], action=[0],
                next_winner=[7], terminal=[True])
    weights = np.full((289, 16), 3)
    weights[:, :3] = [4, 1, 0]
    report = dict(layout=dict(goal_start=1149, goals=16), expanded=71, actions=5)
    library, _ = acting["load_routes"]("blind", bank, weights, report)
    for goal in (0, 1, 2):
        library.begin()
        assert library.choose(np.zeros(1), 17, 1, goal, 256, weights[17, goal]) == 3
    for mode in ("blind", "raw"):
        with pytest.raises(ValueError, match="does not match"):
            acting["load_routes"](mode, dict(bank, mode="unknown"), weights, report)
    if source != "rectified":
        with pytest.raises(ValueError, match="does not match"):
            acting["load_routes"]("rectified", bank, weights, report)
