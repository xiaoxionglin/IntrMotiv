"""Exercise the release parsers against a simulated Slurm CLI, without submitting jobs."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


HERE = Path(__file__).resolve().parent
CONTINUATION = HERE.parent.parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, CONTINUATION / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def accounting(tmp_path, monkeypatch):
    real = tmp_path / "site-bin"
    real.mkdir()
    shim_link = tmp_path / "shim-link"
    shim_link.mkdir()
    (shim_link / "sacct").symlink_to(HERE / "bin/sacct")
    accounting_cli = real / "sacct"
    accounting_cli.write_text(
        f"#!{sys.executable}\n"
        """import json, os, sys
args = sys.argv[1:]
if os.getenv("ECHO_ARGUMENTS"):
    print(json.dumps(args))
    print("site stderr", file=sys.stderr)
    sys.exit(9)
if "-XnhP" in args or "-h" in args:
    print("Usage: sacct")
    sys.exit(0)
assert args[:3] == ["-X", "--noheader", "-P"]
if "--name" in args:
    print(os.environ["FAKE_REGISTRY"])
else:
    states = {"91": ("RUNNING", "0:0"), "92": ("COMPLETED", "0:0"), "93": ("FAILED", "1:0")}
    for job in args[args.index("-j")+1].split(","):
        if job in states:
            print("|".join([job, *states[job]]))
"""
    )
    queue_cli = real / "squeue"
    queue_cli.write_text(f"#!{sys.executable}\n"
                         "import sys\nassert sys.argv[1] == '-h'\n"
                         "if sys.argv[3] == '94': print('94')\n")
    accounting_cli.chmod(0o755)
    queue_cli.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, (HERE / "bin", shim_link, real))))
    return real


@pytest.mark.parametrize("args,expected", [
    (["-XnhP", "-j", "91", "--format=JobIDRaw,State"], ["-X", "--noheader", "-P", "-j", "91", "--format=JobIDRaw,State"]),
    (["-h"], ["-h"]),
    (["-X", "--noheader", "-P", "--name", "two words"], ["-X", "--noheader", "-P", "--name", "two words"]),
    (["--", "-XnhP"], ["--", "-XnhP"]),
])
def test_only_legacy_query_is_rewritten(accounting, monkeypatch, args, expected):
    monkeypatch.setenv("ECHO_ARGUMENTS", "1")
    result = subprocess.run(["sacct", *args], capture_output=True, text=True)
    assert json.loads(result.stdout) == expected
    assert result.returncode == 9
    assert result.stderr.strip() == "site stderr"


def test_missing_real_client_fails_closed(monkeypatch):
    monkeypatch.setenv("PATH", str(HERE / "bin"))
    result = subprocess.run(["sacct", "-XnhP"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "No real Slurm" in result.stderr


def test_released_dependencies(accounting, tmp_path, monkeypatch):
    assert subprocess.check_output([accounting / "sacct", "-XnhP"], text=True).strip() == "Usage: sacct"
    teacher = module("teacher_schedule_for_test", "native/advance.py")
    student = module("student_schedule_for_test", "planner_distillation/native/schedule.py")
    physical = module("physical_schedule_for_test", "physical_audit/schedule.py")
    monkeypatch.setattr(teacher, "ROOT", tmp_path)
    for name, dependencies in [
        ("teacher", lambda job, verified: teacher.live_dependencies([job])),
        ("student", lambda job, verified: student.dependencies([job], verified.append)),
        ("physical", lambda job, verified: physical.lookup_live({job: lambda: verified.append(job)})),
    ]:
        verified = []
        assert dependencies("91", verified) == ["91"]
        assert dependencies("94", verified) == ["94"]  # squeue carries recently submitted rows.
        with pytest.raises(ValueError):
            dependencies("93", verified)
        with pytest.raises(ValueError):
            dependencies("95", verified)
        assert verified == []
        if name != "teacher":
            assert dependencies("92", verified) == []
            assert verified == ["92"]
    # A successful accounted table job still needs the exact sealed trial files.
    (tmp_path / "submitted").mkdir()
    (tmp_path / "submitted/pilot_fresh_0").write_text("92\n")
    with pytest.raises(FileNotFoundError, match="receipt.json"):
        teacher.live_dependencies(["92"])


def test_recovery_preserves_duplicate_guard(accounting, tmp_path, monkeypatch):
    recovery = module("recovery_for_test", "native/recover_releases.py")
    monkeypatch.setattr(recovery, "BASE", tmp_path)
    root = tmp_path / recovery.STUDENT
    root.mkdir()
    monkeypatch.setenv("FAKE_REGISTRY", f"92|gcrl_student_score|{root}")
    with pytest.raises(ValueError, match="Matching Slurm job without a release receipt"):
        recovery.register(recovery.STUDENT)
    assert not (root / "desktop_registration_attempt.json").exists()
