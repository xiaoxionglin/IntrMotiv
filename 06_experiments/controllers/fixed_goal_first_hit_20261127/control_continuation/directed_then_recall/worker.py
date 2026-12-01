"""Reuse the frozen NEMO route actor and exact-start trial runner with one policy change."""
import functools
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
from hybrid import DirectedRecall

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE.parent/"feedback_control_20261201_r1"/"worker.py"


def run(mode,block,goals,*,resume_planning=False,early_actions=None,output_mode=None):
    if mode not in ("aware","blind"):raise ValueError(mode)
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()!="ec1fd1ac7b3f7a35b8b97329ba44961fd1699cb9cd30b664bdb34aab722f0721":
        raise ValueError("Frozen native trial runner changed")
    spec=importlib.util.spec_from_file_location("route_trials",ORIGINAL)
    trial=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trial)
    with np.load(HERE/"corrected.npz") as fit:
        weights=fit["planned_action"]
    modal=np.stack([(weights==a).sum(axis=1) for a in range(5)],axis=1).argmax(axis=1)
    trial.HERE=HERE/(output_mode or mode)
    trial.RouteLibrary=functools.partial(DirectedRecall,resume_planning=resume_planning,early_actions=early_actions,modal=modal if mode=="blind" else None)
    trial.run(block,"route",goals)


if __name__=="__main__":run(sys.argv[1],int(sys.argv[2]),list(map(int,sys.argv[3:])))
