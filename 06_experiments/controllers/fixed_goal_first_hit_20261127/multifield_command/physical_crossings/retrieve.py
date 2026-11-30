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


def retrieve(mode, cohort, launch=None):
    remote_output = Path(REMOTE)/mode/cohort
    expected_report = None
    accounting = None
    if launch is not None:
        if mode != "full":
            raise ValueError("Rebound releases cover the complete panel")
        env = json.loads((launch/"environment.json").read_text())
        submitted = json.loads((launch/"submission.json").read_text())
        if digest(launch/"source.sha256") != submitted["source_manifest_sha256"]:
            raise ValueError("Analysis release differs from reviewed submission")
        label = {"main_r1":"original","stationary_projected_r1":"stationary"}[cohort]
        job = next(row for row in submitted["jobs"] if row["stage"]=="cross_"+label)["job_id"]
        if not job.isdigit():
            raise ValueError("Require a numeric submitted job ID")
        accounting = subprocess.check_output(SSH+[f"sacct -X -P -n -j {job} -o JobID,State,ExitCode,Elapsed"],text=True)
        if not any(line.split("|")[:3]==[job,"COMPLETED","0:0"] for line in accounting.splitlines()):
            raise ValueError("Physical field scoring has no successful completion")
        remote_output = Path(env["crossings"][cohort])
        report = "aggregate/aggregate.json"
        remote_report = str(Path(env["cohort_outputs"][label])/report)
        local_report = HERE.parents[1]/"runtime"/f"full_{label}_results"/report
        expected_report = (remote_report,digest(local_report))
    output = HERE / mode / cohort
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp)/"results"
        directory.mkdir()
        for name in ("summary.json", "path_goal_entries.csv.gz", "matched_prefix_pairs.csv.gz"):
            with (directory/name).open("xb") as stream:
                subprocess.run(SSH + [f"cat {remote_output}/{name}"], check=True, stdout=stream)
        result = json.loads((directory/"summary.json").read_text())
        if expected_report and result["input_sha256"].get(expected_report[0]) != expected_report[1]:
            raise ValueError("Physical crossing result is bound to another full-panel aggregate")
        if accounting:
            (directory/"accounting.txt").write_text(accounting)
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
    parser.add_argument("--launch-dir",type=Path,help="Rebound release with cohort-specific scoring path and job receipts")
    options = parser.parse_args()
    retrieve(options.mode,options.cohort,options.launch_dir)
