"""Render the four singleton executions from the exact original submitted command."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

here = Path(__file__).resolve().parent
runtime = here.parent
parent = json.loads((runtime / "main_submission.json").read_text())
manifest = json.loads((runtime / "main_launch/manifest.json").read_text())
original = next(job for job in manifest["jobs"] if job["job_id"] == "evaluate_03")
submitted = next(job for job in parent["jobs"] if job["job_id"] == "8950237")
original_script = (runtime / "main_launch" / original["script_name"]).read_text()
sha = lambda data: hashlib.sha256(data).hexdigest()
assert sha(original_script.encode()) == original["script_sha256"] == submitted["script_sha256"]
old_argv = original["stages"][0]["argv"]
args_line = original_script.splitlines()[-1]
assert shlex.split(args_line) == old_argv
source_pos = old_argv.index("--sources") + 1
output_pos = old_argv.index("--output") + 1
assert old_argv[source_pos:source_pos + 4] == ["12", "13", "14", "15"]
root = Path(parent["main_root"])
assert old_argv[output_pos] == str(root / "evaluation_sources_03")
jobs = []
for source in range(12, 16):
    name = f"recovery_s{source}"
    output = root / f"evaluation_sources_03_{name}"
    argv = list(old_argv)
    argv[output_pos] = str(output)
    argv[source_pos:source_pos + 4] = [str(source)]
    template = original_script[:original_script.index(args_line)]
    script = template.replace("fh_main_evaluate_03", f"fh_main_{name}").replace(
        "slurm/evaluate_03_", f"slurm/{name}_").replace(
        "test ! -e " + old_argv[output_pos], "test ! -e " + str(output))
    script += shlex.join(argv) + "\n"
    file = here / f"{name}.sbatch"
    file.write_text(script)
    subprocess.run(["bash", "-n", str(file)], check=True)
    assert shlex.split(file.read_text().splitlines()[-1]) == argv
    jobs.append(dict(source=source, argv=argv, output=str(output), script=file.name,
                     script_sha256=sha(file.read_bytes())))
receipt = dict(schema="intrmotiv/single-source-native-recovery/v1", original_job="8950237",
    parent_plan_sha256=parent["effective_plan_sha256"], original_submission_sha256=sha((runtime/"main_submission.json").read_bytes()),
    original_command=old_argv, original_script_sha256=original["script_sha256"], main_root=str(root),
    source_release=parent["source_release"], expected_release=manifest["source_release_record"],
    original_logical_source_panel=[12, 13, 14, 15], jobs=jobs,
    logical_decision_upper_bound=96*512 + 4*3*16*2*(512+256), original_guard=350000,
    maximum_extra_discovery_steps=3*96*512,
    interpretation="All four processes repeat the same fixed discovery seeds. This duplicates physical discovery cost; the logical command panel, discovery and evaluation settings are unchanged.")
(here/"bundle.json").write_text(json.dumps(receipt, indent=2)+"\n")
