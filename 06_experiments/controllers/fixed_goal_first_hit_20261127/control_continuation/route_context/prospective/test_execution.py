"""Exercise the new start contract through the shared native worker without DMLab or Slurm."""

from contextlib import nullcontext, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
SHARED = HERE.parent.parent
sys.path[:0] = [str(HERE), str(SHARED / "route_memory"), str(SHARED / "approach_belief"),
                str(SHARED.parents[3])]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reg = load("prospective_register", HERE / "register.py")
native = load("prospective_native", SHARED / "route_memory/worker.py")
packets = load("packet_io", SHARED.parent / "runtime/command_recovery/adapter.py")


def test_registration_is_complete_and_idempotent(tmp_path):
    (tmp_path / "start_jobs").mkdir()
    for i, seed in enumerate(reg.SEEDS):
        data = dict(command=[str(tmp_path / "start.sh"), str(seed)], job=str(100 + i))
        (tmp_path / f"start_jobs/{seed}.json").write_text(json.dumps(data))
    for selected in (reg.PRIMARY, reg.PRIMARY + reg.SECONDARY):
        (tmp_path / "panel.json").write_text(json.dumps(dict(modes=selected)))
        rows = list(reg.tasks(tmp_path))
        assignments = [(p[0], p[1], g) for _, script, p, _ in rows if script == "run.sh" for g in p[2:]]
        expected = {(m, b, g) for m in selected for b in range(32) for g in range(16)}
        assert len(assignments) == len(expected) and set(assignments) == expected
    # Already acquired seeds may have left Slurm's live dependency database.
    for b in (0, 16):
        dest = tmp_path / f"block_{b:02}/starts"
        dest.mkdir(parents=True)
        (dest / "receipt.json").touch()
    job_ids = [str(1000 + i) for i in range(len(rows))]
    with patch("subprocess.check_output", side_effect=job_ids) as sbatch, redirect_stdout(io.StringIO()):
        reg.register(tmp_path, True)
        reg.register(tmp_path, True)
        assert sbatch.call_count == len(rows)
    pilot = json.loads((tmp_path / "jobs/ordered_0_0.json").read_bytes())["command"]
    assert all(not x.startswith("--dependency") for x in pilot)
    next_job = json.loads((tmp_path / "jobs/ordered_1_0.json").read_bytes())["command"]
    assert "--dependency=afterok:101:1000" in next_job


def test_silent_and_unavailable_starts(tmp_path, monkeypatch):
    from hpc_runs.first_hit_control import dmlab_evaluate as evaluator

    study, old = tmp_path / "ordered", tmp_path / "old"
    study.mkdir(); old.mkdir()
    (old / "worker.py").write_text("from synthetic_table import table\ndef load(block): return table\n")
    (study / "release.sha256").write_text("prospective")
    receipt = tmp_path / "start.json"; receipt.write_text("verified-start")
    monkeypatch.setattr(native, "HERE", study); monkeypatch.setattr(native, "OLD", old)
    zeros = np.zeros((289, 16), dtype=np.int16)
    np.savez(study / "policy.npz", planned_action=zeros, one_step_action=zeros)
    np.savez(study / "library.npz", unused=np.array(0))
    engine = SimpleNamespace(packet=packets.packet, write=packets.write, authenticated_packet=packets.authenticated_packet,
                             lock=lambda *args: nullcontext(), gate_state=lambda *args: None)
    report = dict(layout=dict(width=1165, goal_start=1149, goals=16), expanded=71, actions=5)
    table = SimpleNamespace(WORK=study, digest=packets.sha, environment=lambda: (engine, {}, report, None))
    monkeypatch.setitem(sys.modules, "synthetic_table", SimpleNamespace(table=table))
    native.run(17, "route", [4], start_provider=lambda b: (receipt, None, dict(
        source=None, seed=72501, depth=16, attained=False)), policy_label="ordered")
    absent = study / "results/17_route_4"
    assert not (absent / "trajectory.json").exists()
    assert json.loads((absent / "compact.json").read_bytes())["issued"] is False
    assert json.loads((absent / "compact.json").read_bytes())["times"] == [None] * 16
    packets.authenticated_packet(absent, [packets.sha(study / "release.sha256"), packets.sha(receipt), 17, "ordered", 4])

    counter = [0]; signature = {"state": torch.zeros(1)}
    def replay(seed, prefix):
        counter[0] += len(prefix)
        return 0, 0
    def advance(action):
        counter[0] += 1
        return 1, False
    def encode(obs, rec, command):
        core = torch.zeros(1, 1165)
        if obs:
            core[0, 4 * 71] = 1.
        return None, core, rec + 1
    api = dict(actor=SimpleNamespace(core=SimpleNamespace(Hippo_n_feature=16, expanded_length=71, core_output_size=1136),
                                     action_space=SimpleNamespace(n=5)), device="cpu", replay=replay, advance=advance,
               encode=encode, signature=lambda *args: signature, decisions=lambda: counter[0],
               pose=lambda obs: ([obs, 0, 0], [0, 0, 0]))
    engine.native = lambda work, plan, callback: callback(api, None, evaluator)
    library = SimpleNamespace(begin=lambda: None, choose=lambda *args: 0, retrievals=1, fallbacks=0)
    signed = dict(source=16, repeat=0, prefix=[0] * 16, signature=signature, seed=72502)
    native.run(18, "route", [4], route_adapter=lambda *_: (library, lambda *args: np.zeros(1)),
               start_provider=lambda b: (receipt, signed, dict(source=16, depth=16, attained=True)),
               policy_label="ordered")
    dest = study / "results/18_route_4"
    row = json.loads((dest / "compact.json").read_bytes())
    assert (row["issued"], row["source"], row["start_depth"], row["elapsed"], row["times"][4]) == (True, 16, 16, 1, 1)
    assert counter[0] == 17
    packets.authenticated_packet(dest, [packets.sha(study / "release.sha256"), packets.sha(receipt), 18, "ordered", 4])
