"""Build a native-sized policy table with only the requested DG4 repair."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def corrected_table(option):
    base=HERE.parent/"randomized_native/policy.npz"
    spec=json.loads((HERE/"design.json").read_text())
    tie_spec=json.loads((HERE/"ties.json").read_text())
    if not hashlib.sha256(base.read_bytes()).hexdigest()==spec["policy_sha256"]==tie_spec["parent_sha256"]:
        raise ValueError("Wrong baseline policy")
    with np.load(base) as archive:
        planned=archive["planned_action"].copy()
        direct=archive["one_step_action"]
    if option=="single":
        states=[spec["single"]["state"]]
    elif option=="direct":
        states=np.flatnonzero(planned[:,4]!=direct[:,4])
    elif option in ("strict","ties"):
        states=tie_spec[option]
    else:
        raise ValueError(f"Unknown tabular option {option!r}")
    if np.any(planned[states,4]==direct[states,4]):
        raise ValueError("Patch contains an entry with no changed action")
    planned[states,4]=direct[states,4]
    return planned, direct


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("option",choices=["single","strict","ties","direct"])
    p.add_argument("output",type=Path)
    args=p.parse_args()
    planned,direct=corrected_table(args.option)
    with args.output.open("xb") as f:
        np.savez_compressed(f,planned_action=planned,one_step_action=direct)
