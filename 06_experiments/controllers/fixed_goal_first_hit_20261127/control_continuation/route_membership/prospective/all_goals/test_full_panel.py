"""Exercise mixed-release paths, whole-seed contrasts and exact-start bookkeeping."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[2]


def import_source(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


# Work both in the editable tree and in the flat, hash-bound staged release.
if not (HERE/'shared_verify.py').exists():
    import_source('shared_verify',STUDY/'route_context/prospective/verify.py')
    import_source('uniform_compare',STUDY/'route_context/prospective/uniform/compare.py')
v=import_source('full_membership_verifier',HERE/'verify.py')
from hpc_runs.first_hit_control.physical_crossings import Atlas
from hpc_runs.intrmotiv_study.spatial_contract import SpatialBounds


def fixture(folder,mode,g,start,first_action=0):
    b=start['block']
    f=folder/mode/'results'/f'{b}_route_{g}'
    f.mkdir(parents=True,exist_ok=True)
    actions=[first_action]+[0]*g
    trace=[]
    for t in range(len(actions)+1):
        ids=[t-1] if t else []
        trace.append(dict(elapsed=t,remaining=256-t,action=actions[t] if t<len(actions) else None,
                          position=start['position'],rotation=start['rotation'],winner=ids,exclusive=ids,
                          dg=[float(i in ids) for i in v.GOALS]))
    times=[i+1 if i<=g else None for i in v.GOALS]
    row=dict(block=b,source=16,seed=start['seed'],policy=mode,command=g,issued=True,elapsed=len(actions),
             start_depth=16,censored=False,times=times,feedback_stats={'continuation_checks':0})
    track=dict(command=g,target=g,horizon=256,prefix_seed=start['seed'],source=16,issued=True,
               exact_start_verified=True,commanded=True,physical_done=False,prefix_actions=start['planned_prefix'],
               trajectory=trace,executed_actions=actions,trajectory_end_observed=True,hit_time=len(actions),
               elapsed=len(actions),hit=True,censored=False)
    for name,value in [('compact.json',row),('trajectory.json',track)]:
        (f/name).write_text(json.dumps(value))
    files={k:v.digest(f/k) for k in ('compact.json','trajectory.json')}
    (f/'receipt.json').write_text(json.dumps(dict(binding=[v.DG4_RELEASE if g==4 else 'new','start',b,mode,g],files=files)))
    return f


class TestRecombinedPanel(unittest.TestCase):
    def test_blind_trace_and_receipt_cross_the_archive_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,old=Path(tmp)/'new',Path(tmp)/'old'
            start=dict(block=16,source=16,attained=True,seed=72500,planned_prefix=[0]*16,position=[0,0,0],rotation=[0,0,0])
            atlas=Atlas(dict(bounds=SpatialBounds(-1,1,-1,1),occupancy=np.ones((4,4)),components=np.ones((4,4,16),int)))
            prior={'policies':{}}
            for m in v.MODES:
                for g in v.GOALS:
                    f=fixture(old if g==4 else root,m,g,start)
                    if g==4:
                        prior['policies']['member' if m=='member' else 'member_blind']=dict(receipt_sha256=v.digest(f/'receipt.json'),
                            hit_time=5,elapsed=5,censored=False,mapped_entry=0,unsurveyed=0,outside_atlas=0,
                            feedback_stats={'continuation_checks':0})
            rows,hashes=v.verify_block(root,old,'new',start,'start',prior,atlas)
            self.assertEqual(len(rows),32)
            self.assertEqual(hashes['blind'][4],prior['policies']['member_blind']['receipt_sha256'])
            wrong=deepcopy(prior)
            wrong['policies']['member']['receipt_sha256']='wrong'
            with self.assertRaisesRegex(ValueError,'Archived DG4 receipt'):
                v.verify_block(root,old,'new',start,'start',wrong,atlas)
            # Re-seal the altered DG4 path, giving every file a valid digest.
            # Complete blind prefix checks must nevertheless catch the new action.
            fixture(old,'blind',4,start,first_action=1)
            with self.assertRaisesRegex(ValueError,'Blind path depends on nominal command'):
                v.verify_block(root,old,'new',start,'start',prior,atlas)

    def test_seed_paired_random_control_and_absent_goals(self):
        rows,prior,uniform=[],[],[]
        for b in v.BLOCKS:
            seed=v.SEEDS[b-16]
            # First seed starts at goal 0; all others start silent.
            source=0 if b==16 else 16
            for role in v.MODES:
                for g in v.GOALS:
                    times=[None]*16
                    if source!=16:
                        times[source]=0
                    if role=='member' and g!=source:
                        times[g]=1
                    rows.append(dict(block=b,policy=role,depth=16,seed=seed,source=source,issued=True,
                                     command=g,times=times,censored=False,elapsed=times[g] if times[g] is not None else 256))
                    prior.append(dict(rows[-1],policy='ordered' if role=='member' else 'blind'))
            uniform.append(dict(block=b,depth=16,seed=seed,source=source,attained=True,first_winner=[None]*16,
                                executed=2,physical_terminal=True))
        out=v.summarize(rows,prior,uniform,draws=32)
        self.assertEqual((out['registered_per_policy'],out['issued_noninitial']),(256,255))
        self.assertEqual(out['by_goal']['0']['member']['eligible'],15)
        g=out['by_goal']['4']
        self.assertEqual(g['member_minus_blind']['arrival_pp']['paired_seed_ci95'],[100,100])
        self.assertEqual(g['member_minus_blind']['order_pp']['bounds'],[100,100])
        self.assertEqual(g['member_minus_ordered']['arrival_pp']['bounds'],[0,0])
        self.assertEqual(g['uniform']['order_pp']['bounds'],[0,0])
        self.assertEqual(g['uniform']['time_including_misses']['bounds'],[2,256])
        self.assertEqual(g['member_minus_uniform']['arrival_pp']['bounds'],[0,100])
        with self.assertRaisesRegex(ValueError,'missing'):
            v.summarize(rows[:-1],prior,uniform,draws=2)

    def test_start_rejects_mismatched_motion_and_seed(self):
        meta=dict(block=16,seed=72500,depth=16,source=16,attained=True,signature_sha256='sig',
                  position=[1,2,3],rotation=[0,0,0],planned_prefix=[0]*16)
        prior=dict(meta,start_receipt_sha256='start')
        uniform=dict(prior)
        primary=dict(coverage={'16':dict(meta)},receipts={'16':dict(start='start')})
        v.validate_start(primary,prior,uniform,16,meta,'start')
        for changed in [dict(meta,position=[9,2,3]),dict(meta,seed=72501)]:
            with self.assertRaisesRegex(ValueError,'different starts'):
                v.validate_start(primary,prior,uniform,16,changed,'start')


if __name__=='__main__':
    unittest.main()
