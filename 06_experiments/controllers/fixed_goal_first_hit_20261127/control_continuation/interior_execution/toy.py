"""One ambiguous sensory key after two earlier moves with opposed motor mappings."""
from routes import Anchor, Replay
import json

def run():
    sensor=Anchor(2,goals=2)
    banks={}
    for previous in (0,1):
        bank=Anchor(2,goals=2)
        for action in (0,1):
            goal=action ^ previous
            bank.observe([action],[goal])
            sensor.observe([action],[goal])
        banks[previous]=bank
    out={}
    for k in ('sensory','history'):
        hits=0
        for previous in (0,1):
            for g in (0,1):
                agent=Replay({0:sensor} if k=='sensory' else banks)
                a=agent.choose(0 if k=='sensory' else previous,2,g)
                hits+=int((a^previous)==g)
        out[k]=dict(hits=hits,requests=4)
    return out

if __name__=='__main__':print(json.dumps(run(),indent=2))
