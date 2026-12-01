"""Install the fitted early action table in the existing native handoff controller."""
from pathlib import Path
import sys
import numpy as np
from worker import run

if __name__=="__main__":
    kind=sys.argv[1]
    if kind not in ("hit","signed"):
        raise ValueError("Unexpected action table")
    with np.load(Path(__file__).with_name("actions.npz")) as f:
        early=f[kind]
    run("aware",int(sys.argv[2]),list(map(int,sys.argv[3:])),early_actions=early,output_mode=kind)
