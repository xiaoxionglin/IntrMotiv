"""Parity, tape support, feasible backoff and matched-command control."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.extend(str(HERE.parent / p) for p in ("ordered_routes","route_memory"))
from context import ContextRoutes, ContextBlindRoutes
from order import OrderedRoutes


def store(heads):
    state = np.array([s for head in heads for s in (head,5,7)])
    actions = np.array([a for head in heads for a in (0,0,1 if head == 4 else 3)])
    winner = np.array([w for head in heads for w in (3,3,0 if head == 4 else 1)])
    end = np.tile([False,False,True],len(heads))
    return np.zeros((len(state),1)),state,actions,winner,end


class TestContext(unittest.TestCase):
    def test_one_edge_parity_and_blind_surrogate(self):
        args = store([4,4,9,9])
        base = OrderedRoutes(*args,3)
        cap_one = ContextRoutes(*args,3,max_history=1)
        # expanded.py imports the native launcher for its CLI. Its pure blind class
        # only requires the policy and accepts all query observations in this fixture.
        with patch.dict(sys.modules, {"native":types.ModuleType("native")}):
            blind = ContextBlindRoutes(*args,3,modal=np.zeros(10,dtype=int))
        blind_sequences = []
        for goal in range(3):
            for agent in (base,cap_one,blind):
                agent.begin()
            actions_blind = []
            for t, (state,winner) in enumerate([(4,3),(5,3),(7,3),(9,1),(5,3),(7,3)]):
                feature = np.zeros(1)
                # Change the blind controller's external command and fallback together.
                actions_blind.append(blind.choose(feature,state,winner,goal,12-t,goal))
                for agent in (base,cap_one):
                    action = agent.choose(feature,state,winner,goal,12-t,goal)
                    if agent is base:
                        expected = (action,base.cursor,base.end,base.retrievals,base.fallbacks)
                    else:
                        self.assertEqual((action,agent.cursor,agent.end,agent.retrievals,agent.fallbacks),expected)
            blind_sequences.append(actions_blind)
        self.assertEqual(blind_sequences[0],blind_sequences[1])
        self.assertEqual(blind_sequences[0],blind_sequences[2])

    def test_rare_and_cross_boundary_keys(self):
        agent = ContextRoutes(*store([4,9,9]),3)
        self.assertNotIn((7,5,0,4,0),agent.indices)
        self.assertIn((7,5,0,9,0),agent.indices)
        self.assertFalse(any(len(key)>5 for key in agent.indices))
        self.assertFalse(any(len(key)>3 and key[0]!=7 for key in agent.indices))
        # Two occurrences within one long recording cannot establish support.
        x,s,a,n,e = store([4,4])
        e[2] = False
        agent = ContextRoutes(x,s,a,n,e,3)
        self.assertNotIn((7,5,0,4,0),agent.indices)

    def test_goal_feasible_depth_and_cold_reset(self):
        agent = ContextRoutes(*store([4,4,9,9]),3)
        for goal,action,depth in [(0,1,2),(1,3,1)]:
            agent.begin()
            for s in (4,5):
                self.assertEqual(agent.choose(np.zeros(1),s,3,2,4,0),0)
            self.assertEqual(agent.choose(np.zeros(1),7,3,goal,1,4),action)
            self.assertEqual(agent.lookup_depths[depth],1)
            self.assertEqual(agent.fallbacks,2)
            self.assertEqual(agent.retrievals,sum(agent.lookup_depths)+agent.fallbacks)
        agent.begin()
        self.assertEqual(agent.choose(np.zeros(1),7,3,1,1,2),3)
        self.assertEqual(agent.lookup_depths,[1,0,0,0,0])


if __name__ == "__main__":
    unittest.main()
