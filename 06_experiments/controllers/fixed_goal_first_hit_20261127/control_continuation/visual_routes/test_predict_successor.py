"""Checks that held-out outcomes and adjacent tape starts cannot choose neighbors."""
import unittest

import numpy as np

from predict_successor import evaluate, match_groups, nearest, summarize


class TestSuccessor(unittest.TestCase):
    def test_action_history_boundary_and_earliest_tie(self):
        def meta(state, action, terminal):
            return dict(state=state, action=action, terminal=terminal)

        train = meta([17,34,34,17,34,51,17,34], [0,1,1,2,1,0,2,1], [0,1,1,0,1,1,0,1])
        test = meta([17,34,34,51,34,88], [0,1,1,0,1,4], [0,1,1,0,1,1])
        groups = match_groups(train,test)
        history = {i for _,targets,exact in groups if exact for i in targets}
        self.assertEqual(history,{1})
        # Identical feature vectors at rows 4 and 7 use the earlier training row.
        x = np.array([3,5,4,6,0,5,8,0], dtype=float)[:,None]
        q = np.array([0,0,0,0,0,0],dtype=float)[:,None]
        np.testing.assert_array_equal(nearest(x,q,groups),[0,1,4,5,4,-1])

    def test_only_other_resets_supply_action_matched_rows(self):
        packets = []
        for b in (32,33,34):
            for t in (0,1):
                winners = np.array([1,4,1,4])
                post = np.eye(16)[winners]
                sensor = np.zeros((4,13))
                sensor[:,0] = np.arange(4) + b
                actions = np.array([0,1,0])
                # This action is uniquely supported at one reset.
                if (b,t) == (34,1):
                    actions[0] = 4
                packets.append(dict(block=b,tape=t,actions=actions,unknown_terminal=False,
                                    sensor=sensor,logits=post-0.1,post=post,
                                    state=winners*17+2,winner=winners))
        rows = evaluate(packets)
        valid = rows["support"] > 0
        self.assertEqual(valid.sum(),17)
        for mode in ("raw","rectified","bypass"):
            origin = rows[mode+"_source"][valid]
            self.assertTrue(np.all(rows["block"][origin] != rows["block"][valid]))
            np.testing.assert_array_equal(rows["action"][origin],rows["action"][valid])
            np.testing.assert_array_equal(rows["state"][origin],rows["state"][valid])
            np.testing.assert_array_equal(rows["truth"][origin],rows[mode+"_winner"][valid])
            self.assertTrue(np.all(rows[mode+"_source"][~valid] == -1))
        report = summarize(rows, draws=64)
        actual = report["actual_DG4_entries"]["pooled"]
        self.assertEqual((actual["total"],actual["served"],actual["correct"]["raw"]),(12,11,11))
        interval = report["overall"]["paired_accuracy_served"]["raw_minus_bypass"]["percentile_95"]
        self.assertEqual(interval,[0.0,0.0])


if __name__ == "__main__":
    unittest.main()
