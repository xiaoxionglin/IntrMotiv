"""Recognize witnessed route origins from pre-command features; recover via approximate lookup."""
from collections import defaultdict
import hashlib
import numpy as np
from policy import future_hits


def fingerprint(core):
    x=np.ascontiguousarray(core,dtype="<f4")
    return hashlib.blake2b(x.tobytes(),digest_size=16).digest()


class KnownRoutes:
    def __init__(self, packets):
        self.by_key=defaultdict(list)
        self.packets=packets
        self.times=[]
        for k,packet in enumerate(packets):
            keys,actions,winners=packet["keys"],packet["actions"],packet["winners"]
            if len(keys)!=len(actions) or len(winners)!=len(actions):raise ValueError("Incomplete tape")
            ended=np.zeros(len(actions),bool)
            ended[-1]=True
            times=future_hits(winners,ended,16)
            self.times.append(times)
            for i,key in enumerate(keys):
                self.by_key[bytes(key)].append((k,i))
        self.begin()

    def begin(self):
        self.route=None
        self.exact=0
        self.exact_steps=0

    def choose(self,key,winner,goal,remaining):
        if self.route is not None:
            k,i,end=self.route
            if i>=end or self.packets[k]["winners"][i-1]!=winner:
                self.route=None
        if self.route is None:
            candidates=[(self.times[k][i,goal],k,i) for k,i in self.by_key.get(key,())
                        if 0<self.times[k][i,goal]<=remaining]
            if not candidates:return None
            duration,k,i=min(candidates)
            self.route=(k,i,i+duration)
            self.exact+=1
        k,i,end=self.route
        self.route=(k,i+1,end)
        self.exact_steps+=1
        return int(self.packets[k]["actions"][i])
