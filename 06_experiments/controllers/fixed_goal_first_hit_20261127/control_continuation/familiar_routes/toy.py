"""Enumerate goal queries at known and perceptually aliased starts after blind calibration."""
from pathlib import Path
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"route_memory"))
from memory import KnownRoutes,fingerprint

def run():
    data=[]
    for s in range(7):
        for a in range(2):
            positions=(s+(1 if a==0 else -1)*np.arange(7))%7
            keys=np.stack([np.frombuffer(fingerprint([p]),dtype=np.uint8) for p in positions[:-1]])
            data.append(dict(keys=keys,actions=np.full(6,a),winners=positions[1:]))
    model=KnownRoutes(data)
    scores={}
    for mode in ("familiar","motor_reversal"):
        hits=cost=0
        for s in range(7):
            for g in range(7):
                if s==g:continue
                model.begin()
                p=s
                for step in range(1,13):
                    a=model.choose(fingerprint([p]),p,g,13-step)
                    if a is None:break
                    movement=1 if a==0 else -1
                    p=(p+(movement if mode=="familiar" else -movement))%7
                    if p==g:break
                hits+=p==g
                cost+=step if p==g else 12
        scores[mode]=dict(arrivals=hits,requests=42,mean_time=cost/42)
    assert scores["familiar"]==dict(arrivals=42,requests=42,mean_time=2.)
    return scores
if __name__=="__main__":print(json.dumps(run(),indent=2))
