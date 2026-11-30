import json
from pathlib import Path

import pytest
import torch

from worker import CONTROLS, Primitive, classify, verify


def registered():
    return json.loads((Path(__file__).parent/"inputs.json").read_text())["starts"]


def trace(sample, time):
    return dict(position=sample["pose"][:3],rotation=sample["pose"][3:],dg=sample["dg"],winner=sample["winner"],
                elapsed=time)


def branch(rec, action, post):
    return dict(source=rec["source"],repeat=rec["repeat"],action=action,
                positive_control=action==rec["positive_action"],post=post)


def test_exact_positive_control_and_censored_terminal():
    rec=registered()[0]
    action=rec["positive_action"]
    prior=rec["archived"][str(action)]["post"]
    row=dict(exact_start_verified=True,prefix_seed=rec["seed"],prefix_actions=rec["prefix"],executed_actions=[action],
             elapsed=1,command=11,physical_done=False,successor_unknown=False,source=rec["source"],repeat=rec["repeat"],
             trajectory=[trace(rec["initial"],0),trace(prior,1)])
    assert verify(row,rec,action,True)["post"]==prior
    row["trajectory"][1]["position"]=[0.,0.,0.]
    with pytest.raises(ValueError,match="replication"):
        verify(row,rec,action,True)
    row.update(physical_done=True,successor_unknown=True,trajectory=row["trajectory"][:1],executed_actions=[1])
    assert verify(row,rec,1,False)["post"] is None


def test_pair_control_unknown_and_complete_actions():
    starts=registered()
    rows=[]
    for rec in starts:
        a=rec["positive_action"]
        for action,post in ((a,rec["archived"][str(a)]["post"]),(1,dict(winner=[])),(2,None)):
            rows.append(branch(rec,action,post))
    assert [r["verdict"] for r in classify(starts,rows)]==["unknown_physical_successor"]*2
    for item in rows:
        if item["action"]==2:
            item["post"]={"winner":[11] if item["source"]==4 else []}
    pairs=classify(starts,rows)
    assert pairs[0]["common_actions"]==[2]
    assert pairs[1]["verdict"]=="different_actions_required"
    with pytest.raises(ValueError,match="Incomplete"):
        classify(starts,rows[:-1])
    rows[0]["post"]={"winner":[11]}
    with pytest.raises(ValueError,match="exact control"):
        classify(starts,rows)


def test_forced_choice_is_independent_of_observation():
    for a in range(5):
        policy=Primitive(layout=None,action=a)
        for core in (torch.ones(1,1165),torch.zeros(1,1165)):
            assert int(policy(core,None,None).argmax())==a
    assert [(r["source"],r["repeat"],r["positive_action"]) for r in registered()]==[(*k,a) for k,a in CONTROLS.items()]
