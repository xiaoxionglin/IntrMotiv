"""Fetch scored physical-entry summaries and tables only; verify before publishing locally."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REMOTE = "/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/physical_crossings_1130_r1"
SSH = ["ssh","-F","/dev/null","-o","IdentityAgent=none","-o","IdentitiesOnly=yes","-o","BatchMode=yes",
       "-o","ConnectTimeout=15","-i",str(Path.home()/".ssh/id_ed25519_NEMO2_v2"),"fr_xl1014@nemo2-login.nemo.uni-freiburg.de"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retrieve(mode, cohort):
    output = HERE / mode / cohort
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp)/"results"
        directory.mkdir()
        for name in ("summary.json", "path_goal_entries.csv.gz", "matched_prefix_pairs.csv.gz"):
            with (directory/name).open("xb") as stream:
                subprocess.run(SSH + [f"cat {REMOTE}/{mode}/{cohort}/{name}"], check=True, stdout=stream)
        result = json.loads((directory/"summary.json").read_text())
        n_sources = 12 if mode=="partial" else 16
        if (result["schema"] != "intrmotiv/physical-crossing-comparison/v1"
                or result["included_sources"] != list(range(n_sources))
                or result["issued_goal_panel"] != list(range(16))
                or digest(HERE.parents[4]/"hpc_runs/first_hit_control/physical_crossings.py") != result["implementation_sha256"]):
            raise ValueError("Input panel or scorer identity differs")
        for name, rows in (("path_goal_entries.csv.gz",2*n_sources*3*16*16),
                           ("matched_prefix_pairs.csv.gz",2*n_sources*3*15*14)):
            if digest(directory/name) != result["output_sha256"][name]:
                raise ValueError("Retrieved table hash mismatch")
            with gzip.open(directory/name,"rt",newline="") as stream:
                if sum(1 for _ in csv.DictReader(stream)) != rows:
                    raise ValueError("Retrieved row denominator mismatch")
        directory.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("partial","full"))
    parser.add_argument("cohort",choices=("main_r1","stationary_projected_r1"))
    options = parser.parse_args()
    retrieve(options.mode,options.cohort)
