"""Fresh-cohort denominator, observed command swap, censor bounds and replay checks."""
import json
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hpc_runs.first_hit_control.physical_crossings import Atlas
from hpc_runs.intrmotiv_study.spatial_contract import SpatialBounds
from verify import digest, summarize, verified_panel


def save(path, data):
    path.write_text(json.dumps(data))


def fixture(root, mode, goal, flip_action=False):
    path = root/mode/"results"/f"0_route_{goal}"
    path.mkdir(parents=True,exist_ok=True)
    seed=72500
    elapsed=goal+1
    actions=[0]*elapsed
    if flip_action:
        actions[0]=1
    trace=[]
    for t in range(elapsed+1):
        ids=[t-1] if t else []
        dg=[float(g in ids) for g in range(16)]
        trace.append(dict(elapsed=t,remaining=256-t,action=actions[t] if t<elapsed else None,
                          position=[0.,0.,0.],rotation=[0.,0.,0.],dg=dg,winner=ids,exclusive=ids))
    times=[g+1 if g<=goal else None for g in range(16)]
    row=dict(block=0,source=16,seed=seed,policy=mode,command=goal,issued=True,elapsed=elapsed,
             censored=False,times=times)
    track=dict(command=goal,target=goal,horizon=256,prefix_seed=seed,source=16,issued=True,
               exact_start_verified=True,commanded=True,physical_done=False,prefix_actions=[],trajectory=trace,
               executed_actions=actions,trajectory_end_observed=True,hit_time=elapsed,elapsed=elapsed,
               hit=True,censored=False)
    save(path/"compact.json",row)
    save(path/"trajectory.json",track)
    files={k:digest(path/k) for k in ("trajectory.json","compact.json")}
    save(path/"receipt.json",dict(binding=["release","start",0,mode,goal],files=files))


class TestProspectiveVerifier(unittest.TestCase):
    def test_blind_trace_and_missing_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            atlas=Atlas(dict(bounds=SpatialBounds(-1,1,-1,1),occupancy=np.ones((4,4)),
                             components=np.ones((4,4,16),dtype=int)))
            available=dict(attained=True,source=16,planned_prefix=[],position=[0,0,0],rotation=[0,0,0],seed=72500)
            modes=("ordered","blind")
            rows=[]
            for mode in modes:
                for goal in range(16):
                    fixture(root,mode,goal)
                panel, _, _ = verified_panel(root,mode,0,available,"release","start",atlas)
                for depth in (0,16):
                    rows.extend(dict(r,depth=depth) for r in panel)
                    for r in panel:
                        rows.append(dict(r,source=None,issued=False,seed=72501,depth=depth,
                                         censored=True,elapsed=0,times=[None]*16))
            path = Path(__file__).resolve().parents[2] / "revisit_control/score.py"
            spec = importlib.util.spec_from_file_location("paired_scores", path)
            scorer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(scorer)
            with patch("verify.SEEDS",range(72500,72502)), patch.dict(sys.modules, paired_scores=scorer):
                result=summarize(rows,modes)
            for depth in (0,16):
                sums=result[depth]["policies"]["ordered"]
                self.assertEqual((sums["registered"],sums["issued_noninitial"],sums["unissued"],sums["silent_starts"]),
                                 (32,16,16,1))
                self.assertEqual(sums["arrival_bounds_all_registered"],[.5,1.])
                self.assertEqual(sums["grounded_noninitial"]["order_bounds"],[0.,0.])
                self.assertEqual(sums["field_order_bounds"],[0.,0.])
                est=result[depth]["seed_cluster"]["estimates"]
                self.assertEqual(est["issued_noninitial"]["ordered_minus_blind"]["arrival"]["percentile_95"],[0.,0.])
                self.assertEqual(est["all_potential_noninitial"]["ordered"]["arrival"]["bounds"],[.5,1.])
                self.assertEqual(est["all_potential_noninitial"]["ordered"]["order"]["bounds"],[-.5,.5])
            fixture(root,"blind",3,flip_action=True)
            with self.assertRaisesRegex(ValueError,"Blind path depends"):
                verified_panel(root,"blind",0,available,"release","start",atlas)


if __name__=="__main__":
    unittest.main()
