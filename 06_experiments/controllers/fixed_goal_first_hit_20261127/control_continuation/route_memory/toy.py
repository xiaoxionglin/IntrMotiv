"""Closed-loop route retrieval from reward-free walks in both latent motor contexts."""
import json
import numpy as np
from policy import RouteLibrary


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
    s,a,y,terminal=map(np.asarray,zip(*rows))
    # No sensory context reveals the motor mapping.
    features=np.zeros((len(s),1))
    library=RouteLibrary(features,s,a,y,terminal.astype(bool),7)
    hits=time=order=pairs=0
    for start in range(7):
        for mode in range(2):
            paths={}
            for g in range(7):
                if start==g:continue
                library.begin()
                p=start
                path={p:0}
                for t in range(1,13):
                    act=library.choose([0],p,p,g,13-t,int((g-p)%7>3))
                    p=(p+(1 if (act^mode)==0 else -1))%7
                    path.setdefault(p,t)
                    if p==g:break
                paths[g]=path
                hits+=g in path
                time+=path.get(g,12)
            for g,p in paths.items():
                for c,q in paths.items():
                    if g==c:continue
                    first=lambda path:path.get(g,13)<path.get(c,13)
                    order+=int(first(p))-int(first(q))
                    pairs+=1
    return dict(hits=hits,requests=84,mean_time=time/84,order=order/pairs)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
