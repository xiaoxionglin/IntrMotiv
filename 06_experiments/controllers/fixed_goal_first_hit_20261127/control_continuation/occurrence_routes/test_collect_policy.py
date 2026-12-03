from types import SimpleNamespace

import numpy as np

import collect_policy
from collect_policy import plan, policy
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key


def test_focused_collection_replays_the_planners_action_from_a_known_state():
    tape = dict(position=np.array([[0, 0], [300, 0]]), rotation=np.zeros((2, 3)),
                actions=[1], projection_input=np.array([[1., 0.], [0., 1.]]))
    model = PoseModel([tape])
    localizer = PoseBelief([tape], pose_key)
    choose = policy(model, localizer, np.array([300, 0]))
    assert choose(np.array([1., 0.]), None, 2, 3) == 1
    centers = np.array([[0, 0], [300, 0]])
    assert {row[0] for row in plan(0, centers)}.isdisjoint(row[0] for row in plan(1, centers))


def test_entry_point_dispatches_native_callback_and_checks_its_packet(monkeypatch, tmp_path):
    seen = []

    def native(work, study, callback):
        assert callable(callback)
        seen.append("callback")

    def authenticated_packet(path, binding):
        assert path.name == "replica_0"
        seen.append("receipt")

    engine = SimpleNamespace(native=native, authenticated_packet=authenticated_packet)
    worker = SimpleNamespace(environment=lambda: (engine, {}, None, None), digest=str, WORK=tmp_path)
    spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module: None))
    monkeypatch.setattr(collect_policy.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(collect_policy.importlib.util, "spec_from_file_location", lambda *args: spec)
    monkeypatch.setattr(collect_policy.importlib.util, "module_from_spec", lambda spec: worker)
    tape = dict(position=np.array([[0, 0], [300, 0]]), rotation=np.zeros((2, 3)),
                actions=[1], projection_input=np.array([[1., 0.], [0., 1.]]))
    monkeypatch.setattr(collect_policy, "tapes", lambda archive: [(32, tape)])
    collect_policy.run(tmp_path, 0)
    assert seen == ["callback", "receipt"]
