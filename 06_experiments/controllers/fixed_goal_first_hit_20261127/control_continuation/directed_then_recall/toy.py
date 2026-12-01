"""Execute the handoff from the actual state reached after one quarter of a toy deadline."""
from pathlib import Path
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"route_memory"))
from hybrid import DirectedRecall


def run():
    rng=np.random.default_rng(42)
    rows=[]
    for ep in range(64):
        p=int(rng.integers(7))
        mode=int(rng.integers(2))
        for t in range(32):
            a=int(rng.integers(2))
            y=(p+(1 if (a^mode)==0 else -1))%7
            rows.append((p,a,y,t==31))
            p=y
    s,a,y,end=map(np.asarray,zip(*rows))
    model=DirectedRecall(np.zeros((len(s),1)),s,a,y,end.astype(bool),7)
    hits=time=order=pairs=0
    for start in range(7):
        for mode in range(2):
            paths={}
            for g in range(7):
                if start==g:continue
                model.begin()
                p=start
                path={p:0}
                for t in range(1,13):
                    # Scale the phase boundary to three of twelve moves.
                    remaining=193 if t<=3 else 13-t
                    a=model.choose([0],p,p,g,remaining,int((g-p)%7>3))
                    p=(p+(1 if (a^mode)==0 else -1))%7
                    path.setdefault(p,t)
                    if p==g:break
                paths[g]=path
                hits+=g in path
                time+=path.get(g,12)
            for g,p in paths.items():
                for c,q in paths.items():
                    if c==g:continue
                    first=lambda path:path.get(g,13)<path.get(c,13)
                    order+=int(first(p))-int(first(q))
                    pairs+=1
    assert hits==84 and order>0
    return dict(hits=hits,requests=84,mean_time=time/84,order=order/pairs)


if __name__=="__main__":print(json.dumps(run(),indent=2))
