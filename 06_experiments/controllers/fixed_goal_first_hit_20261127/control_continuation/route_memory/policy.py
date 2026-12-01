"""Lookup and follow reward-free motor sequences, checking predicted winners at execution."""
import numpy as np
from scipy.spatial import cKDTree


def future_hits(next_winners, terminal, goals, horizon=256):
    """First hit including this action; zero means unavailable by the deadline."""
    times = np.zeros((len(next_winners),goals),dtype=np.int16)
    delay = np.full(goals,horizon+1)
    for i in range(len(times)-1,-1,-1):
        if terminal[i]:
            delay.fill(horizon+1)
        delay = np.minimum(horizon+1,delay+1)
        if next_winners[i] < goals:
            delay[next_winners[i]]=1
        times[i]=np.where(delay<=horizon,delay,0)
    return times


class RouteLibrary:
    def __init__(self, features, state, action, next_winner, terminal, goals, neighbors=32):
        self.features, self.state, self.action = features, state, action
        self.next_winner, self.goals = next_winner, goals
        self.times = future_hits(next_winner,terminal,goals)
        self.neighbors = neighbors
        # A previous action helps discriminate approaches on a repeated sensor pattern.
        # Index a second group with no history for cold starts or unsupported transitions.
        self.groups={}
        for i,s in enumerate(state):
            self.groups.setdefault((int(s),),[]).append(i)
            if i and not terminal[i-1]:
                key=(int(s),int(state[i-1]),int(action[i-1]))
                self.groups.setdefault(key,[]).append(i)
        self.indices={}
        for key,rows in self.groups.items():
            idx=np.asarray(rows)
            self.indices[key]=idx,cKDTree(features[idx])
        self.begin()

    def begin(self):
        self.cursor=None
        self.end=None
        self.previous=None
        self.retrievals=0
        self.fallbacks=0

    def retrieval_keys(self, state):
        if self.previous is not None:
            yield (state, *self.previous)
        yield (state,)

    def rank(self, candidates, distances, goal):
        return np.lexsort((candidates, distances, self.times[candidates,goal]))[0]

    def choose(self, feature, state, winner, goal, remaining, fallback):
        if self.cursor is not None and (self.cursor>=self.end or self.next_winner[self.cursor-1]!=winner):
            self.cursor=None
        if self.cursor is None:
            self.retrievals+=1
            for key in self.retrieval_keys(state):
                if key not in self.indices:
                    continue
                rows,tree=self.indices[key]
                dist,loc=tree.query(feature,k=min(self.neighbors,len(rows)))
                indices=rows[np.atleast_1d(loc)]
                times=self.times[indices,goal]
                valid=(times>0)&(times<=remaining)
                if valid.any():
                    # Shortest witnessed path among matches, then distance and replay row.
                    candidates=indices[valid]
                    best=self.rank(candidates, np.atleast_1d(dist)[valid], goal)
                    if best is None:
                        continue
                    self.cursor=int(candidates[best])
                    self.end=self.cursor+int(self.times[self.cursor,goal])
                    break
        if self.cursor is None:
            act=int(fallback)
            self.fallbacks+=1
        else:
            act=int(self.action[self.cursor])
            self.cursor+=1
        self.previous=(state,act)
        return act
