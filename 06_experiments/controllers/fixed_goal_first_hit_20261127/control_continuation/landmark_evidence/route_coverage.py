"""Count grounded alternative continuations on every existing goal-blind tape."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from fit import digest, load_tapes


def band(step):
    if step==0:return "start"
    if step==1:return "one_move"
    if step<8:return "moves_2_to_7"
    if step<64:return "moves_8_to_63"
    return "moves_64_to_255"


def run(root):
    tapes, hashes=load_tapes(root)
    counts=defaultdict(Counter)
    for block in range(32,48):
        bank=[p for p in tapes if p["block"]==block]
        if len(bank)!=4 or any(len(p["actions"])!=256 or p["unknown_terminal"] for p in bank):
            raise ValueError("Incomplete 256-move tape")
        for t in range(256):
            groups=defaultdict(list)
            for p in bank:
                prefix=tuple(map(int,p["actions"][:t]))
                groups[prefix].append(p)
            for paths in groups.values():
                keys={bytes(p["key"][t]) for p in paths}
                sources={int(p["winner"][t]) for p in paths}
                if len(keys)!=1 or len(sources)!=1:raise ValueError("Same physical prefix failed to reproduce")
                source=sources.pop()
                goals=set(range(16))-{source}
                observed=set().union(*(set(p["winner"][t+1:].tolist()) for p in paths)) & goals
                branches=len({tuple(map(int,p["actions"][t:])) for p in paths})
                labels = (band(t), "interior") if t else ("start",)
                for group in labels:
                    rec=counts[group]
                    rec["unique_prefixes"]+=1
                    rec["visits"]+=len(paths)
                    rec["visits_with_alternatives"]+=len(paths)*int(branches>1)
                    rec["unique_prefixes_with_alternatives"]+=int(branches>1)
                    rec["eligible_requests"]+=len(goals)*len(paths)
                    rec["witnessed_requests_by_tape_end"]+=len(observed)*len(paths)
    return dict(records=counts,calibration_hashes=hashes,release=digest(root/"release.sha256"))

if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
