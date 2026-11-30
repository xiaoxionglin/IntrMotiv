"""Render a fresh successor release from the frozen merger, scorer and native command."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
V1 = RUNTIME/"recovered_full_analysis"
VIRTUAL = RUNTIME/"virtual_source_recovery"
SINGLE = RUNTIME/"original_source_recovery"
CROSSINGS = RUNTIME.parent/"multifield_command/physical_crossings"
ENV = json.loads((V1/"environment.json").read_text())
OLD = Path(ENV["launch"])
BASE = OLD.parent
LAUNCH = BASE/"complete_panel_recovery_v2"
MAIN = BASE/"main_r1"
STATIONARY = BASE/"stationary_projected_r1"
CROSS = BASE/"physical_crossings_1130_r1"
UNION = "evaluation_sources_03_union_v2"
REMOTE_PY = "/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def replace(template, before, after):
    if before not in template:
        raise ValueError(f"Expected original source text {before!r}")
    return template.replace(before, after)


def native_argv(text):
    return shlex.split(next(s for s in text.splitlines() if s.startswith(REMOTE_PY + " -m ")))


def prepare(out, recovered, additional_plan=None, preview_pending=False):
    if not {13,14} <= recovered <= {13,14,15}:
        raise ValueError("Preserve source 12. Recover each previously failed source.")
    out.mkdir(parents=True, exist_ok=False)
    evidence = read(SINGLE/"bundle.json")
    merge_release = read(VIRTUAL/"launch.json")
    merged = MAIN/UNION
    jobs = []
    for index, orig in enumerate(evidence["jobs"]):
        src = orig["source"]
        argv = orig["argv"].copy()
        if src in recovered:
            dest = MAIN/f"evaluation_sources_03_recovery2_s{src}"
            argv[argv.index("--output")+1] = str(dest)
            plan_path = RUNTIME/"command_recovery/plan.json" if src in (13,14) else additional_plan
            if not plan_path or src not in read(plan_path)["sources"]:
                raise ValueError(f"Missing reviewed command-recovery plan for {src}")
            row = dict(mode="command_blocks",recovery_launch=str(Path(read(plan_path)["release"])/"plan.json"),
                       recovery_launch_sha256=digest(plan_path))
        else:
            dest = Path(orig["output"])
            summary = SINGLE/f"source_{src}/summary.json"
            if src == 15 and not summary.exists() and preview_pending:
                row = dict(mode="pending_print_only")
            else:
                row = dict(mode="native", job_id=str(8963433+index), summary_sha256=digest(summary))
        jobs.append(dict(source=src, argv=argv, output=str(dest), **row))
    evidence.update(jobs=jobs, legacy_merge_path=str(Path(merge_release["staging"])/"merge.py"),
                    legacy_merge_sha256=merge_release["file_hashes"]["merge.py"],
                    prior_aborted_jobs=["8950237",*[str(8963433+src-12) for src in sorted(recovered)]])
    write(out/"bundle.json", evidence)
    shutil.copyfile(VIRTUAL/"anchors.json", out/"anchors.json")
    shutil.copyfile(VIRTUAL/"test_merge.py", out/"fixture_panel.py")
    shutil.copyfile(VIRTUAL/"merge.py", out/"original_merge.py")
    shutil.copyfile(HERE/"merge.py", out/"merge.py")
    shutil.copyfile(HERE/"test_costs.py", out/"test_costs.py")
    shutil.copyfile(HERE/"submit.py", out/"submit.py")
    # Freeze absolute upstream source identities separately from this thin release.
    upstream = {str(OLD/"source.sha256"):digest(V1/"source.sha256"),
                str(CROSS/"files.sha256"):digest(CROSSINGS/"files.sha256"),
                str(Path(merge_release["staging"])/"launch.sha256"):digest(VIRTUAL/"launch.sha256")}
    checks = "".join(f'echo "{v}  {p}" | sha256sum --check --status\n'
                     f'(cd {Path(p).parent} && sha256sum --check --quiet {Path(p).name})\n' for p,v in upstream.items())
    env = dict(ENV, launch=str(LAUNCH), analysis_release=str(OLD), upstream_sha256=upstream,
               recovered_source_shard=UNION, cohort_outputs={c:old.replace("full_analysis_recovery_v1","full_analysis_recovery_v2")
                                                           for c,old in ENV["cohort_outputs"].items()},
               crossings={c:str(LAUNCH/"physical"/c) for c in ("main_r1","stationary_projected_r1")})
    write(out/"environment.json", env)
    if digest(RUNTIME/"field_reuse_audit.json") != next(s.split()[0] for s in (V1/"source.sha256").read_text().splitlines() if s.endswith("  field_reuse_audit.json")):
        raise ValueError("Field archive receipt changed")
    shutil.copyfile(RUNTIME/"field_reuse_audit.json", out/"field_reuse_audit.json")
    (out/"run_cohort.py").write_text(replace(replace((V1/"run_cohort.py").read_text(),
        "evaluation_sources_03_union_v1", UNION), "full_analysis_recovery_v1","full_analysis_recovery_v2"))
    merge_cmd = f'"$python" {LAUNCH}/merge.py {LAUNCH}/bundle.json {LAUNCH}/anchors.json {merged}'
    template = (VIRTUAL/"stationary.sbatch").read_text()
    if digest(VIRTUAL/"stationary.sbatch") != merge_release["file_hashes"]["stationary.sbatch"]:
        raise ValueError("Frozen stationary native script changed")
    native = replace(replace(template, "evaluation_sources_03_union_v1", UNION), "evaluate_union03_", "evaluate_union03_v2_")
    native = replace(native, 'set -euo pipefail', f'set -euo pipefail\n(cd {LAUNCH} && sha256sum --check --quiet source.sha256)\n'+checks)
    before, after = native_argv(template), native_argv(native)
    expected = before.copy()
    for key in ("--baseline", "--output"):
        idx = expected.index(key)+1
        expected[idx] = expected[idx].replace("evaluation_sources_03_union_v1",UNION)
    if after != expected:
        raise ValueError("Unexpected change to native candidate arguments")
    (out/"candidate.sbatch").write_text(native)
    for stage in ("qualify","merge","original","stationary","cross_original","cross_stationary"):
        base = (V1/"original.sbatch").read_text().split('"$python" run_cohort.py original')[0]
        # Retain the qualified Python module search path in the immutable original release.
        base = replace(base,str(OLD),str(LAUNCH))
        base = replace(base,f"PYTHONPATH={LAUNCH}:",f"PYTHONPATH={OLD}:")
        base = replace(base,"fh_recovery_original",f"fh_v2_{stage}")
        base = replace(base,"slurm/original_",f"slurm/{stage}_")
        base += checks
        if stage == "qualify":
            command = '"$python" -m pytest -q -p no:cacheprovider test_costs.py\n'
            for c in ("original","stationary"):
                command += f'"$python" run_cohort.py {c} --print-only > slurm/{c}_commands_"$SLURM_JOB_ID".json\n'
        elif stage == "merge":
            command = merge_cmd
        elif stage.startswith("cross_"):
            c = "main_r1" if stage=="cross_original" else "stationary_projected_r1"
            report = BASE/c/"full_analysis_recovery_v2/aggregate/aggregate.json"
            command = f'mkdir -p {LAUNCH}/physical\n"$python" {CROSS}/physical_crossings.py --report {report} --field-audit {OLD}/field_reuse_audit.json --field-npz {env["field_npz"]} --output {LAUNCH}/physical/{c}'
        else:
            command = f'"$python" run_cohort.py {stage}'
        (out/(stage+".sbatch")).write_text(base+command+'\nsha256sum --check --quiet source.sha256\n')
    frozen = sorted(out.iterdir())
    (out/"source.sha256").write_text("".join(f"{digest(p)}  {p.name}\n" for p in frozen))
    return dict(launch=str(LAUNCH), source_manifest_sha256=digest(out/"source.sha256"), unchanged_source_shards=[0,1,2],
        original_source_modes=[(r["source"],r["mode"]) for r in jobs], preserved_native_summaries={r["job_id"]:r["summary_sha256"] for r in jobs if r["mode"]=="native"},
        baseline=str(merged), stationary_candidate=str(STATIONARY/UNION), prior_native_argv=before, new_native_argv=after,
        scientific_native_argv_change=["--baseline PATH", "--output PATH"], analyses=env["cohort_outputs"], physical=env["crossings"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--recovered", type=int, nargs="+", required=True)
    p.add_argument("--additional-plan",type=Path,help="Plan for source 15 only if its original recovery failed")
    p.add_argument("--pending-15-print-only",action="store_true",help="Render an unstageable local preview while source 15 is running")
    a = p.parse_args()
    print(json.dumps(prepare(a.output, set(a.recovered), a.additional_plan, a.pending_15_print_only), indent=2))
