"""Apply the frozen physical crossing/approach audit to authenticated student packets."""

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
# A flat NEMO analysis release packages the byte-identical table scorer under this alias.
SCORER_FILE = HERE / "table_physical_score.py"
if not SCORER_FILE.is_file():
    SCORER_FILE = HERE.parents[1] / "physical_audit/score.py"
spec = importlib.util.spec_from_file_location("fixed_goal_physical_score", SCORER_FILE)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def panel_result(histories, paths):
    sources = sorted({s for s, _ in histories})
    own = []
    initial = []
    pairs = []
    for source, repeat in histories:
        commands = paths[source, repeat]
        initial.append((commands[source], source))
        for g in score.GOALS:
            if g == source:
                continue
            own.append((commands[g], g))
            for rival in score.GOALS:
                if rival not in (source, g):
                    pairs.append(
                        score.paired(commands[g], commands[rival], source, g, rival)
                    )
    group = score.score_group(own, pairs, sources)
    return dict(
        histories=len(histories),
        source_ids=sources,
        initial_winner=score.own_summary(initial),
        all_noninitial=group,
        per_goal={
            g: score.score_group(
                [r for r in own if r[1] == g],
                [r for r in pairs if r["goal"] == g],
                sources,
            )
            for g in score.GOALS
        },
    )


def analyze_student(rows, cohort, panels, audit_path, fields_path, checkpoint_hash):
    """Consume canonical own-command rows only; the caller verifies packets and sealed start provenance.

    Map each declared (source,repeat,command) to one row, including explicit unissued rows. A
    history may appear in more than one named panel. Evaluate each physical path only once.
    """
    audit_path, fields_path = Path(audit_path), Path(fields_path)
    audit = score.read(audit_path)
    if (
        audit["all_recorded_checks_passed"] is not True
        or audit["artifacts"]["checkpoint"]["sha256"] != checkpoint_hash
    ):
        raise ValueError(
            "Student and independent field atlas require the same certified donor"
        )
    atlas = score.Atlas(score.load_field(audit_path, fields_path, len(score.GOALS)))
    distances = score.FootprintDistances(atlas)
    normalized = {}
    for name, members in panels.items():
        group = [tuple(h) for h in members]
        if len(set(group)) != len(group):
            raise ValueError("Duplicate history within a physical panel")
        normalized[name] = group
    paths = {}
    for source, repeat in sorted({h for group in normalized.values() for h in group}):
        if source not in score.GOALS or repeat < 0:
            raise ValueError("Unknown source or repeat")
        commands = {}
        start = None
        for g in score.GOALS:
            key = source, repeat, g
            if key not in rows:
                raise ValueError(
                    "Missing physical command record; retain explicit unissued outcomes"
                )
            row = rows[key]
            if (
                tuple(row[k] for k in ("source", "repeat", "command")) != key
                or row["policy"] != "distilled"
                or row["cohort"] != cohort
                or row["target"] != g
                or row["commanded"] is not True
            ):
                raise ValueError("Student own-command row or cohort binding differs")
            path = score.compact_path(row, atlas, distances)
            commands[g] = path
            if path is not None:
                if start is None:
                    start = path["start"]
                elif start != path["start"]:
                    raise ValueError(
                        "Student commands did not share their posed and observed start"
                    )
        paths[source, repeat] = commands
    return dict(
        schema="intrmotiv/student-physical-command-audit/v1",
        cohort=cohort,
        donor_sha256=checkpoint_hash,
        atlas_sha256=score.file_hash(fields_path),
        audit_sha256=score.file_hash(audit_path),
        table_scorer_sha256=score.file_hash(SCORER_FILE),
        student_scorer_sha256=score.file_hash(__file__),
        panels={
            name: panel_result(histories, paths)
            for name, histories in normalized.items()
        },
    )
