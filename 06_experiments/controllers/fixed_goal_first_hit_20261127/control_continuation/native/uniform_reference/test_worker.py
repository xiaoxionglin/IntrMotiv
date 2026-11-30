from types import SimpleNamespace

import numpy as np
import pytest
import torch

from worker import trace_seed


class Fake:
    def __init__(self, terminal):
        self.clock, self.terminal = 0, terminal
        self.actor = SimpleNamespace(action_space=SimpleNamespace(n=5))

    def fresh(self, seed):
        self.clock = 0
        return 0, -1

    def advance(self, action):
        self.clock += 1
        return self.clock, self.clock == self.terminal

    def encode(self, obs, state):
        assert state == obs-1
        return None, torch.tensor([[int(obs == 0), int(obs != 0)]]), obs

    def api(self):
        return dict(actor=self.actor, fresh=self.fresh, advance=self.advance, encode=self.encode,
                    decisions=lambda:self.clock, signature=lambda obs,state: (obs, state),
                    pose=lambda obs: (torch.zeros(3), torch.zeros(3)))


EVALUATOR = SimpleNamespace(_same_signature=lambda x,y:x==y, current_core_dg=lambda actor,core:core,
                            _goal_ids=lambda dg,mode:[int(dg.argmax())])


def test_shared_stream_reaches_two_anchors_and_omits_terminal_autoreset():
    seed = 51000
    first = int(np.random.default_rng(seed).integers(5))
    anchors = [dict(source=0,repeat=0,prefix=[],signature=(0,-1)),
               dict(source=1,repeat=0,prefix=[first],signature=(1,0))]
    stream = trace_seed(Fake(4).api(), EVALUATOR,seed,anchors)
    assert stream["checked"] == [[0,0,0],[1,0,1]]
    assert len(stream["actions"]) == len(stream["observations"]) == 4 and stream["physical_terminal"]
    assert stream["actions"][0] == first and stream["observations"][-1]["winner"] == 1
    anchors[1]["signature"] = (1,99)
    with pytest.raises(ValueError, match="signature"):
        trace_seed(Fake(4).api(), EVALUATOR,seed,anchors)
