"""Fit the context model to unlabelled reward-free ring episodes; test every request."""
import json
import numpy as np
from model import fit, plan, posterior


def evaluate():
    rng = np.random.default_rng(42)
    size = 7
    episodes = np.repeat(np.arange(64),32)
    step = np.tile(np.arange(32),64)
    state, action, successor = [], [], []
    for e in range(64):
        p = rng.integers(size)
        motor = rng.integers(2)
        for t in range(32):
            a = rng.integers(2)
            result = (p+(1 if (a^motor)==0 else -1))%size
            state.append(p)
            action.append(a)
            successor.append(result)
            p = result
    s,a,y = map(np.array,(state,action,successor))
    counts = np.zeros((size,2,size))
    np.add.at(counts,(s,a,y),1)
    pooled = counts/counts.sum(axis=-1,keepdims=True)
    initial = rng.uniform(.25,.75,len(s))
    kernels,fit_info = fit(s,a,y,episodes,step,pooled,initial,0)
    q = plan(kernels,np.arange(size),size,0)
    summary = {}
    for mode in ("pooled","filter","blind_filter"):
        q_mode = plan(np.stack([pooled]*2),np.arange(size),size,0) if mode=="pooled" else q
        hits = time = order = comparisons = 0
        for p0 in range(size):
            for motor in range(2):
                paths = {}
                for g in range(size):
                    if g==p0:continue
                    p = p0
                    belief = np.array([.5,.5])
                    path = {p:0}
                    for t in range(1,13):
                        scores = np.tensordot(belief,q_mode[:,p],axes=1)
                        a = (scores.mean(axis=1) if mode=="blind_filter" else scores[:,g]).argmax()
                        dest = (p+(1 if (a^motor)==0 else -1))%size
                        belief = posterior(belief,kernels[:,p,a,dest],0)
                        path.setdefault(dest,t)
                        p = dest
                        if p==g: break
                    hits += g in path
                    time += path.get(g,12)
                    paths[g] = path
                for g, path in paths.items():
                    for c, rival in paths.items():
                        if c==g:continue
                        first=lambda d: d.get(g,13) < d.get(c,13)
                        order+=int(first(path))-int(first(rival))
                        comparisons+=1
        n = size*(size-1)*2
        summary[mode]=dict(hits=hits,requests=n,mean_time=time/n,order=order/comparisons)
    if summary["filter"]["hits"] != n or summary["filter"]["order"]<=summary["pooled"]["order"]:
        raise ValueError(f"Unresolved toy control: {summary}")
    return dict(fit=fit_info,policies=summary)


if __name__=="__main__":
    print(json.dumps(evaluate(),indent=2))
