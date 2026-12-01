from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score import outcome, subtract
from diagnose import diagnose
from toy import evaluate, fit


def test_deadline_and_rank_can_disagree():
    out=diagnose()
    assert out["strata"]["both"]["starts"]==9
    assert out["strata"]["blind_only"]["starts"]-out["strata"]["planner_only"]["starts"]==5
    totals=out["score_numerators"]
    assert totals["planned"]-totals["blind"]==31
    assert totals["blind"]-totals["rival_command"]==41


def test_unknown_does_not_count_as_miss():
    row=dict(times=[None]*16,issued=True,censored=True,elapsed=17)
    assert np.array_equal(outcome(row,4),[0,1])
    row["times"][2]=10
    assert np.array_equal(outcome(row,4,2),[0,0])
    assert np.array_equal(subtract(outcome(row,4),np.array([.25,.75])),[-.75,.75])


def test_simulation_uses_one_entry_for_the_fork():
    planned=fit(True)
    fixed={**planned,"fork":1}
    full=fit(False)
    assert planned["fork"]==0 and full["fork"]==1
    assert evaluate(fixed)==evaluate(full)
    assert sum(planned[k]!=v for k,v in fixed.items())==1


def test_full_panel_known_fix_and_no_other_command_change():
    from score import summarize, SOURCES, OPTIONS
    data={}
    for b in range(120):
        s=SOURCES[b%15]
        rows=[]
        for p in OPTIONS:
            for cmd in (range(16) if p=="planned" else [4]):
                times=[None]*16
                times[s]=0
                t=256
                if cmd!=4 or p=="single":
                    times[cmd]=0 if cmd==s else 1
                    t=times[cmd]
                rows.append(dict(block=b,source=s,seed=88000+16*b,policy=p,command=cmd,times=times,
                                 issued=True,censored=False,elapsed=t))
        data[b]=rows
    out=summarize(data)["policies"]
    assert out["single"]["arrival"]["bounds"]==[1,1]
    assert out["single"]["arrival_vs_planned"]["gain_only"]==120
    assert out["single"]["order"]["bounds"]==[1,1]
    assert np.allclose(out["strict"]["order"]["bounds"],0)
    assert out["single"]["joint_improvement_holm_p"]<1e-20
    assert all(v["bounds"]==[0,0] for v in out["single"]["other_goal_order_delta"].values())


def test_deployable_tables_change_only_the_declared_actions():
    from apply_table import corrected_table, HERE
    with np.load(HERE.parent/"randomized_native/policy.npz") as parent:
        original=parent["planned_action"]
    differences={}
    for name,n in (("single",1),("strict",10),("ties",225),("direct",235)):
        table,_=corrected_table(name)
        states,goals=np.nonzero(original!=table)
        assert np.all(goals==4) and len(states)==n
        differences[name]=set(states)
    assert differences["single"]<=differences["strict"]
    assert differences["strict"].isdisjoint(differences["ties"])
    assert differences["strict"]|differences["ties"]==differences["direct"]
