"""Score familiar verification and the unfamiliar matched pilot with the common estimator."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from revisit_control.score import run


if __name__ == "__main__":
    groups = {
        "unfamiliar": (["native.json.gz","../route_memory/native.json.gz"], (0,5,10,15), ("route","ordered_route","corrected","archived_blind")),
        "expanded": (["expanded.json.gz","../directed_then_recall/native.json.gz"], range(16,32), ("transfer_ordered","transfer_shortest","transfer_blind","directed_aware","directed_blind")),
        "familiar": (["verified.json.gz","../anchor_routes/native.json.gz"], range(48,64), ("select","ordered_familiar","blind")),
    }
    out = {}
    for group,(files, blocks, policies) in groups.items():
        scores = run([HERE/f for f in files],blocks)
        out[group] = {p:scores[p] for p in policies}
    print(json.dumps(out,indent=2,allow_nan=False))
