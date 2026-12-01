"""Regression cases for identical-start contrasts, censoring and denominator checks."""
import copy
import importlib.util
from pathlib import Path
import pytest

MODULE = Path(__file__).with_name("score.py")
spec = importlib.util.spec_from_file_location("route_feedback_score",MODULE)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def sample():
    starts = {16:(0,71256),17:(1,71272)}
    rows = []
    for block,(source,seed) in starts.items():
        for policy in ("candidate","control"):
            for g in range(16):
                elapsed = 0 if g==source else g+1
                times = [None]*16
                times[source] = 0
                times[g] = elapsed
                rows.append(dict(block=block,seed=seed,source=source,issued=True,elapsed=elapsed,policy=policy,
                                 command=g,censored=False,times=times))
    return rows,starts


def test_goal_discordance_retains_different_wins_at_different_starts():
    rows,starts=sample()
    for r in rows:
        if r["command"]==4 and (r["policy"],r["block"]) in (("candidate",16),("control",17)):
            r["times"][4]=None
            r["elapsed"]=256
    result=score.summarize(rows,starts,"candidate",["control"],draws=25)
    summary=result["paired"]["control"]["by_goal"][4]
    assert summary["discordance"]==dict(both_hit=0,candidate_only=1,control_only=1,both_missed=0,unresolved=0)
    assert summary["arrival_pp"]["bounds"]==[0,0]
    assert result["policies"]["candidate"]["all"]["requests"]==30


def test_censored_target_and_early_time_remain_bounded():
    rows,starts=sample()
    row=next(r for r in rows if (r["block"],r["command"],r["policy"])==(16,4,"candidate"))
    row.update(elapsed=37,censored=True)
    row["times"][4]=None
    result=score.summarize(rows,starts,"candidate",["control"],draws=25)
    summary=result["paired"]["control"]["by_goal"][4]
    assert summary["discordance"]["unresolved"]==1
    assert summary["arrival_pp"]["bounds"]==[-50,0]
    assert summary["decisions"]["bounds"]==[16,125.5]


@pytest.mark.parametrize("reason",["missing","duplicate","seed","early","nonabsorbing"])
def test_panels_must_have_complete_matched_execution(reason):
    rows,starts=sample()
    if reason=="missing": rows.pop()
    elif reason=="duplicate": rows.append(copy.deepcopy(rows[0]))
    elif reason=="seed": rows[-1]["seed"]+=1
    elif reason=="early": rows[-1]["times"][15]=None
    else: rows[-1]["elapsed"]+=1
    with pytest.raises(ValueError):
        score.panel_rows(rows,starts,("candidate","control"))
