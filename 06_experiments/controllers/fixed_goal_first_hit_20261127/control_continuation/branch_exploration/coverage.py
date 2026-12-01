"""Find exactly which approach and DG pairs lack calibration witnesses."""
from pathlib import Path
import json
import sys
from design import BLOCKS, MOVES, ROUNDS, SCHEMES
from experiment import load


def audit(folder):
    banks = {scheme:load(folder,scheme,BLOCKS[0],0)[0] for scheme in SCHEMES}
    rows = []
    count = MOVES*ROUNDS
    for i, block in enumerate(BLOCKS):
        for action in range(MOVES):
            by_scheme = {k:[p for p in v[i*count:(i+1)*count] if p["actions"][0]==action]
                         for k,v in banks.items()}
            source, = {int(p["winner"][1]) for paths in by_scheme.values() for p in paths}
            key, = {bytes(p["key"][1]) for paths in by_scheme.values() for p in paths}
            eligible = set(range(16)) - {source}
            def missed(paths):
                seen = {int(w) for p in paths for w in p["winner"][2:]}
                return sorted(eligible - seen)
            rows.append(dict(block=block,action=action,source=source,origin=key.hex(),
                             tapes={k:len(v) for k,v in by_scheme.items()},
                             missing={k:missed(v) for k,v in by_scheme.items()},
                             pooled_missing=missed(sum(by_scheme.values(),[]))))
    return rows


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve()),allow_nan=False))
