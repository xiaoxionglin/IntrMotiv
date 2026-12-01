"""Verify the frozen job dependencies and resumable scheduler registration."""
import json
from pathlib import Path
import runpy
from unittest.mock import patch


REGISTER = runpy.run_path(str(Path(__file__).with_name("register.py")))


def test_complete_registration_runs_once(tmp_path):
    rows = list(REGISTER["tasks"]())
    queries = [(args[1], args[2], goal) for _, _, args, _ in rows if args and args[0] == "act"
               for goal in args[3:]]
    expected = {(b, mode, goal) for b in (34, 42) for mode in ("aware", "blind") for goal in range(16)}
    assert len(queries) == 64 and set(queries) == expected
    work = {name: set(deps) for name, _, _, deps in rows}
    collections = {name for name, _, args, _ in rows if args and args[0] == "collect"}
    assert len(collections) == 12 and work["aware_34_4"] == collections
    assert work["physical"] == set(work) - collections - {"physical"}
    for i, (name, _, _, deps) in enumerate(rows):
        assert set(deps).issubset({n for n, *_ in rows[:i]})
    ids = [str(n + 1001) for n in range(len(rows))]
    with patch("subprocess.check_output", side_effect=ids) as scheduler:
        REGISTER["register"](tmp_path, True)
        REGISTER["register"](tmp_path, True)
        assert scheduler.call_count == len(rows) == 30
    saved = [json.loads(p.read_bytes())["job"] for p in (tmp_path / "jobs").glob("*.json")]
    assert set(saved) == set(ids)
