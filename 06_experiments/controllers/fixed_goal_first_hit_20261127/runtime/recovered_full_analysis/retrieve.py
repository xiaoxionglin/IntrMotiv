"""Retrieve completed, hash-certified summaries, first events and selected PNGs via SSH."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

here = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["original", "stationary"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    submission = json.loads((here/"submission.json").read_text())
    job = next(j for j in submission["jobs"] if j["cohort"] == args.cohort)
    root = Path(json.loads((here/"environment.json").read_text())["cohort_outputs"][args.cohort])
    sha = lambda value: hashlib.sha256(value).hexdigest()
    ssh = ["ssh","-F","/dev/null","-o","IdentityAgent=none","-o","IdentitiesOnly=yes","-o","BatchMode=yes",
           "-o","ConnectTimeout=15","-i",str(Path.home()/".ssh/id_ed25519_NEMO2_v2"),
           "fr_xl1014@nemo2-login.nemo.uni-freiburg.de"]
    if args.output.exists() or not re.fullmatch(r"\d+",job["job_id"]):
        raise ValueError("Expected new output directory and numeric submitted job ID")
    accounting = subprocess.check_output(ssh+[f"sacct -X -P -n -j {job['job_id']} -o JobID,State,ExitCode,Elapsed"],text=True)
    if not any(row.split("|")[:3] == [job["job_id"],"COMPLETED","0:0"] for row in accounting.splitlines()):
        raise ValueError("Analysis job still lacks successful accounting")
    record_bytes = subprocess.check_output(ssh+[f"cat {root}/retrieval.json"])
    receipt = json.loads(record_bytes)
    if (receipt["cohort"] != args.cohort or receipt["job_id"] != job["job_id"] or
            receipt["source_manifest_sha256"] != sha((here/"source.sha256").read_bytes())):
        raise ValueError("Completed results differ from the reviewed analysis release")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        directory=Path(temp)/"results"
        directory.mkdir()
        (directory/"retrieval.json").write_bytes(record_bytes)
        (directory/"accounting.txt").write_text(accounting)
        for name, info in receipt["outputs"].items():
            if not re.fullmatch(r"[a-zA-Z0-9_]+(/[a-zA-Z0-9_]+)?\.(json|csv|csv\.gz|png)",name):
                raise ValueError(f"Unrecognized light artifact: {name}")
            dest = directory/name
            dest.parent.mkdir(exist_ok=True)
            with dest.open("xb") as stream:
                subprocess.run(ssh+[f"cat {root / name}"],stdout=stream,check=True)
            if dest.stat().st_size != info["bytes"] or sha(dest.read_bytes()) != info["sha256"]:
                raise ValueError(f"Changed remote artifact: {name}")
        # The held-out source 12–15 analysis needs its exact matched start
        # signatures. The production receipt hashes all four input summaries.
        union_dir = root.parent/"evaluation_sources_03_union_v1"
        union_bytes = subprocess.check_output(ssh+[f"cat {union_dir}/summary.json"])
        if sha(union_bytes) != receipt["input_summaries"][str(union_dir)]:
            raise ValueError("Recovered fourth-source summary differs from the aggregate input")
        (directory/"recovered_source_summary.json").write_bytes(union_bytes)
        directory.rename(args.output)

if __name__ == "__main__":
    main()
