"""Fit reward-free transition counts on a small fork and execute each policy in its true states."""
from collections import Counter, defaultdict
import json

STATES = ("early","fork","other","good","bad","r_early","r_fork","r_other","G","dead")
STARTS = {"early":.2, "fork":.3, "other":.5}
# Each list is the ten equiprobable outcomes of a state-action pair.
def successors(s, a):
    if s in STARTS and a == 2:
        return ["r_"+s]*10
    if s == "early":
        return ["G"]*10
    if s == "fork":
        return ["bad"]*10 if a == 0 else ["G"]*8 + ["dead"]*2
    if s == "good" or s == "r_early":
        return ["G"]*10
    if s == "r_fork":
        return ["G"]*5 + ["dead"]*5
    return ["dead"]*10


def fit(alias):
    counts=defaultdict(Counter)
    encode=lambda s: "merged" if alias and s in ("good","bad") else s
    for s in STATES:
        for a in range(3):
            # Exploratory traffic visits the good corridor nine times as often.
            counts[encode(s),a].update([encode(n) for n in successors(s,a)]*(9 if s=="good" else 1))
    value=defaultdict(float)
    greedy={}
    for _ in range(4):
        new_value={}
        for s in {encode(x) for x in STATES}:
            q=[sum(n*(1 if t=="G" else .99*value[t]) for t,n in counts[s,a].items()) /
               counts[s,a].total() for a in range(3)]
            greedy[s]=max(range(3),key=q.__getitem__)
            new_value[s]=max(q)
        value=new_value
    return {s:greedy[encode(s)] for s in STATES}


def evaluate(policy):
    def events(s, remaining, rival_seen):
        if s=="G":
            return 1, int(not rival_seen)
        if not remaining or s=="dead":
            return 0,0
        paths=[events(t,remaining-1,rival_seen or t.startswith("r_")) for t in successors(s,policy[s])]
        return tuple(sum(values)/len(values) for values in zip(*paths))
    return [sum(weight*events(s,3,False)[i] for s,weight in STARTS.items()) for i in range(2)]


if __name__=="__main__":
    compressed=fit(True)
    complete=fit(False)
    fixed={**compressed,"fork":1}
    blind={s:2 for s in STATES}
    assert compressed["fork"]==0 and complete["fork"]==1
    out={k:evaluate(p) for k,p in (("blind",blind),("compressed",compressed),("single_entry",fixed),("full_state",complete))}
    assert out["compressed"][0]<out["blind"][0]<out["single_entry"][0]
    assert out["compressed"][1]>out["blind"][1]
    print(json.dumps(out,indent=2))
