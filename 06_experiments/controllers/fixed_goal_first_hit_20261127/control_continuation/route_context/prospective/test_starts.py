"""Verify unscreened acquisition, terminal accounting, packet integrity and registration."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import start_register
import starts


class Fixture:
    def __init__(self, terminal, active):
        self.terminal = terminal
        self.active = active
        self.decisions = 0
        self.actor = object()

    def fresh(self, seed):
        self.time = 0
        return torch.tensor([seed % 11]), torch.tensor([0])

    def advance(self, action):
        self.time += 1
        self.decisions += 1
        return torch.tensor([self.time]), self.time == self.terminal

    def encode(self, obs, state):
        return None, self.active if self.time == 0 else None, state + obs

    def signature(self, obs, state):
        return dict(__state=state.clone(), __position=torch.tensor([self.time, 1, 0]),
                    __rotation=torch.zeros(3), observation=obs.clone())

    def replay(self, seed, actions):
        obs, state = self.fresh(seed)
        for action in actions:
            _, _, state = self.encode(obs, state)
            obs, done = self.advance(action)
            assert not done
        return obs, state

    def capture(self, seed, actions):
        api = {k: getattr(self, k) for k in ("actor", "fresh", "advance", "encode", "signature", "replay")}
        api["decisions"] = lambda: self.decisions
        evaluator = SimpleNamespace(current_core_dg=lambda actor, core: core,
                                    _goal_ids=lambda dg, mode: [] if dg is None else [dg],
                                    _same_signature=lambda a, b: all(torch.equal(x, b[k]) for k, x in a.items()))
        return starts.capture(api, evaluator, seed, actions)


@pytest.mark.parametrize("terminal", [None, 1, 16])
def test_unscreened_endpoints_and_packet_binding(tmp_path, terminal):
    seed, actions = starts.schedule(19)
    assert starts.schedule(3) == (72503, [])
    assert seed == 72503 and actions == np.random.default_rng([20261201, seed]).integers(5, size=16).tolist()
    fixture = Fixture(terminal, 8)
    retained = fixture.capture(seed, actions)
    (tmp_path / "starts.sha256").write_text("frozen acquisition\n")
    for block, (start, cost) in zip((3, 19), retained):
        folder = tmp_path / f"block_{block:02}/starts"
        folder.mkdir(parents=True)
        payload = folder / "starts.pt"
        torch.save({"fresh": {} if start is None else {start["source"]: [start]}}, payload)
        meta = starts.metadata(tmp_path, block, start, cost)
        rec = dict(meta, files={"starts.pt": starts.digest(payload)})
        (folder / "receipt.json").write_text(json.dumps(rec))
        recovered, receipt = starts.read_start(tmp_path, block)
        assert receipt["attained"] == (recovered is not None)
        if block == 3:
            assert receipt["source"] == 8 and cost == 0
        else:
            assert receipt["source"] == (None if terminal is not None else 16)
            assert cost == (terminal if terminal is not None else 16)
            assert receipt["verification_cost"] == (16 if terminal is None else 0)
            assert receipt["executed_prefix"] == actions[:cost]
    assert fixture.decisions == (32 if terminal is None else terminal)
    (tmp_path / "starts.sha256").write_text("different release\n")
    with pytest.raises(ValueError, match="binding differs"):
        starts.read_start(tmp_path, 19)


def test_silent_unscreened_reset_is_included():
    seed, actions = starts.schedule(16)
    raw, perturbed = Fixture(None, None).capture(seed, actions)
    assert raw[0]["source"] == perturbed[0]["source"] == 16


def test_registration_covers_the_fixed_seed_streams_once(tmp_path):
    assert start_register.SEEDS == starts.SEEDS
    with patch("subprocess.check_output", side_effect=[str(i) for i in range(1000, 1016)]) as scheduler:
        start_register.register(tmp_path, True)
        start_register.register(tmp_path, True)
        assert scheduler.call_count == 16
    for i, seed in enumerate(starts.SEEDS):
        record = json.loads((tmp_path / "start_jobs" / f"{seed}.json").read_bytes())
        assert record["command"][-2:] == [str(tmp_path / "start.sh"), str(seed)]
        assert ("--dependency=afterok:1000" in record["command"]) == (i > 0)
