"""Submit two ordinary recovery analysis jobs after CPU qualification and review."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

launch = Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130")
qualification = "8963444"
dependencies = {"original": "8963445", "stationary": "8963446"}
old = ["8950237", "8950569", "8951063", "8951341"]
approved_manifest = "a5bfd9434016cf13667f4c1772ff4c7180dbc8c4002ee17c1d705841f658fefa"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(launch/"source.sha256") == approved_manifest
subprocess.run(["sha256sum", "-c", "--quiet", "source.sha256"], check=True, cwd=launch)
ids = old + [qualification] + list(dependencies.values())
accounting = subprocess.check_output(["sacct","-X","-P","-n","-j",",".join(ids),"-o","JobID,State,ExitCode,Elapsed"],text=True)
states = {line.split("|")[0]: line.split("|")[1:] for line in accounting.splitlines()}
assert states[qualification][:2] == ["COMPLETED","0:0"] and states[old[0]][:2] == ["FAILED","134:0"]
assert "67 passed" in (launch/"slurm/qualification_8963444.out").read_text()
oldqueue = subprocess.check_output(["squeue","-h","-j",",".join(old[1:]),"-o","%i|%T|%R|%E"],text=True)
for job, parent in [("8950569","8950237"),("8951063","8950237"),("8951341","8951063")]:
    if states[job][0] == "PENDING":
        assert any(line.startswith(job+"|PENDING|") and "afterok:"+parent in line for line in oldqueue.splitlines()), oldqueue
    else:
        assert states[job][0] in ("FAILED", "CANCELLED", "TIMEOUT"), states[job]
env = json.loads((launch/"environment.json").read_text())
receipt = dict(schema="intrmotiv/recovered-native-analysis-submission/v1", source_manifest_sha256=approved_manifest,
               qualification=qualification, old_dependency_accounting=accounting, old_queue=oldqueue, jobs=[])
output = launch/"slurm/production_submission.json"
for cohort, dependency in dependencies.items():
    assert states[dependency][0] in ["PENDING", "RUNNING"], states[dependency]
    assert not Path(env["cohort_outputs"][cohort]).exists()
with output.open("x") as stream:
    json.dump(receipt,stream)
for cohort, dependency in dependencies.items():
    script = launch/(cohort+".sbatch")
    command = ["sbatch","--parsable","--dependency=afterok:"+dependency,str(script)]
    result = subprocess.run(command,cwd=launch,text=True,capture_output=True)
    record = dict(cohort=cohort, command=command, stdout=result.stdout, stderr=result.stderr,
                  returncode=result.returncode, job_id=result.stdout.strip().split(";")[0],
                  script_sha256=sha(script), dependency=dependency, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  rendered_commands_sha256=sha(launch/f"slurm/commands_{cohort}_{qualification}.json"))
    receipt["jobs"].append(record)
    output.write_text(json.dumps(receipt,indent=2)+"\n")
    result.check_returncode()
    assert record["job_id"].isdigit()
print(json.dumps(receipt,indent=2))
