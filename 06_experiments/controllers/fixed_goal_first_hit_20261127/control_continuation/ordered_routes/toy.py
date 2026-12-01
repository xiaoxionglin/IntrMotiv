"""Execute each chosen branch on a graph with short, crowded routes to both goals."""
import json
import numpy as np
from order import OrderedRoutes
from policy import RouteLibrary

def run():
    # Two short paths cross DG2. The two longer paths pass only through silent nodes.
    paths = ((2,0), (2,1), (3,3,0), (3,3,1))
    records = [(0 if step==0 else 10*branch+step+1, branch, successor, step==len(path)-1)
               for branch,path in enumerate(paths) for step,successor in enumerate(path)]
    states,actions,winners,terminal = map(np.array,zip(*records))
    out = {}
    for cls in (RouteLibrary,OrderedRoutes):
        agent = cls(np.zeros((len(records),1)), states, actions, winners, terminal, 3)
        trace = []
        for g in range(3):
            agent.begin()
            branch = agent.choose([0], 0, 3, g, 4, 0)
            causal_path = paths[branch]
            seen = []
            for t,w in enumerate(causal_path):
                if t:
                    move = agent.choose([0],10*branch+t+1,seen[-1],g,4-t,0)
                    assert move == branch
                seen.append(w)
                if w == g:
                    break
            trace.append(seen)
        def first(g,h,path):
            return g in path and (h not in path or path.index(g)<path.index(h))
        order = sum(int(first(g,h,trace[g])) - int(first(g,h,trace[h]))
                    for g in range(3) for h in range(3) if g!=h)/6
        agent.begin()
        direct = agent.choose([0],0,2,0,4,0)
        out[cls.__name__] = dict(paths=trace, arrivals=sum(g in path for g,path in enumerate(trace)),
                                 order=order, first_action_after_rival=direct)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
