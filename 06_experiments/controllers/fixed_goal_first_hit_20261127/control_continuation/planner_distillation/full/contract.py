"""Frozen releases, start panels and student-specific qualification for full evaluation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127")
FULL = BASE / "action_model_distilled_full_20261130_r1"
TABLE = BASE / "action_model_native_20261130_r1"
PILOT = BASE / "action_model_distilled_native_20261130_r1"
V2 = BASE / "action_model_score_20261130_v2"
PILOT_STARTS = {(0, 0), (8, 0)}
GOALS = range(16)
COHORTS = ("original", "fresh")
WEIGHTS = "8554fd46fdf3354d57b6d00ff10482d874ad19e6e52f6dd8297a9a943e39f32c"
FROZEN = {TABLE:"178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576",
          PILOT:"242cd41bddb04d8aff24b8b99e8a17a6c5f17067e7f33b21c30fb6b2401e5c2e",
          V2:"3322e8d00eeb26e624d06fa69e5ca9e1be02418baf80aadae9afdadb75117207"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pilot_outcome(report):
    output = report["output"]
    student = output["policies"]["distilled"]
    lo, hi = student["first_bounds"]
    if (report["weights_sha256"] != WEIGHTS or report["new_commands"] != 32 or
            set(map(tuple,output["histories"])) != PILOT_STARTS or not -1 <= lo <= hi <= 1):
        raise ValueError("Invalid student pilot identity or ordered outcome bounds")
    complete=(student["issued"] == student["requests"] == 30 and
              all(output["blind"][k] is True for k in ("complete","same_actions","same_pose_and_dg")) and
              output["policies"]["blind"]["first_bounds"] == [0.,0.])
    if report["qualified"] is not True or not complete:
        return "unqualified"
    positive=lo>0
    if report["student_positive_matched_mean"] is not positive:
        raise ValueError("Student pilot selection flag disagrees with its numerical evidence")
    return "expand" if positive else "qualified_nonpositive"


def valid_gate(report):
    try:
        return pilot_outcome(report)=="expand"
    except ValueError:
        return False


def check_sources():
    for release,expected in FROZEN.items():
        if digest(release/"files.sha256") != expected:
            raise ValueError(f"Unexpected frozen release: {release}")
    if FULL != HERE:
        raise ValueError("Live expansion requires the separate allocated release")
    subprocess.run(["sha256sum","--quiet","-c","files.sha256"],cwd=FULL,check=True)


def evidence(*, recompute=False):
    check_sources()
    report = PILOT/"student_pilot.json"
    if not report.is_file():
        raise ValueError("Missing student-specific matched pilot")
    if recompute:
        # The original scorer publishes a file even for matching scores. Recompute
        # against the sealed inputs inside a temporary view, preserving both pilots.
        scorer=imported("frozen_student_pilot_score", PILOT/"score.py")
        with TemporaryDirectory(dir=FULL) as tmp:
            view=Path(tmp)
            members={line.split("  ",1)[1].split("/",1)[0] for line in (PILOT/"files.sha256").read_text().splitlines()}
            for name in members | {"packets","files.sha256"}:
                (view/name).symlink_to(PILOT/name)
            scorer.HERE=view
            scorer.run()
            if (view/report.name).read_bytes()!=report.read_bytes():
                raise ValueError("Student gate differs from independently recomputed packet evidence")
    if digest(PILOT/"decoder_and_final_layer.pt") != WEIGHTS:
        raise ValueError("Student checkpoint differs")
    return pilot_outcome(read(report)),dict(student_pilot=digest(report), starts_receipt=digest(TABLE/"starts/receipt.json"),
                                           full_manifest=digest(FULL/"files.sha256"), weights=WEIGHTS)


def check_gate(*,recompute=False):
    outcome,record=evidence(recompute=recompute)
    if outcome!="expand":
        raise ValueError(f"Full expansion requires a positive student gate: {outcome}")
    return record


def imported_pilot(cohort,source,repeat):
    return cohort == "fresh" and (source,repeat) in PILOT_STARTS


def student_root(cohort,source,repeat):
    return PILOT if imported_pilot(cohort,source,repeat) else FULL


def panels_for(cohort, histories, seeds):
    all_starts = sorted(histories)
    panels = {"all":all_starts}
    if cohort == "fresh":
        pilot = sorted(PILOT_STARTS)
        if any(h not in seeds for h in pilot):
            raise ValueError("Qualified student pilot lacks a discovery seed")
        screen_seeds = {seeds[h] for h in pilot}
        remaining = [h for h in all_starts if h not in PILOT_STARTS]
        panels.update(pilot=pilot, nonpilot=remaining, seed_disjoint=[
            h for h in remaining if h in seeds and seeds[h] not in screen_seeds])
    return panels


def independent_support(histories, seeds, index):
    result = {}
    for goal in GOALS:
        eligible = [(s,r) for s,r in histories if s!=goal]
        issued = [(s,r) for s,r in eligible if index["distilled",s,r,goal,goal]["issued"]]
        result[goal] = dict(declared=len(eligible),issued=len(issued),decision_seeds=sorted({seeds[h] for h in issued}))
    return dict(by_goal=result,zero_independent_seeds=[g for g,v in result.items() if not v["decision_seeds"]],
                one_independent_seed=[g for g,v in result.items() if len(v["decision_seeds"])==1],
                all_targets_have_multiple_independent_seeds=all(len(v["decision_seeds"])>=2 for v in result.values()))
