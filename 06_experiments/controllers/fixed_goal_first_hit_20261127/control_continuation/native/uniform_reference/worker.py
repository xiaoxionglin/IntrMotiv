"""Replay six sealed uniform-action discovery streams on their original native runtime."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess

import numpy as np
import torch


BASE = Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127")
TABLE = BASE / "action_model_native_20261130_r1"
RELEASE = BASE / "fresh_uniform_reference_20261130_r1"
TABLE_SHA = "178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576"
STARTS_RECEIPT_SHA = "f79194bf0da307bbe5ae6195f6c58e5411382fe0a628a8cbe684f252e82b44e1"
STARTS_SHA = "a17dd1623d05c49510acbfcd934f6a2a8b50d3add172a15e6bfe1724f6960a35"
DONOR_SHA = "f35464c7e058df3ac51b676d5560470aa3cddd3c57f02ed1c0012a5fbcfaed38"
HORIZON = 256


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def command():
    return ["sbatch", "--parsable", "--partition=cpu", "--constraint=milan", "--ntasks=1",
            "--cpus-per-task=2", "--mem=12G", "--time=00:45:00", "--job-name=dg_uniform_fresh",
            f"--chdir={RELEASE}", f"--output={RELEASE}/slurm/%j.out", f"--error={RELEASE}/slurm/%j.err",
            str(RELEASE/"run.sh")]


def load_starts(root):
    """Require the pin of the actual 48 sealed fresh histories and complete source vocab."""
    if (digest(root/"files.sha256") != TABLE_SHA or digest(root/"starts/receipt.json") != STARTS_RECEIPT_SHA
            or digest(root/"starts/starts.pt") != STARTS_SHA):
        raise ValueError("Changed native release or sealed starts")
    receipt = read(root/"starts/receipt.json")
    if receipt["binding"] != [TABLE_SHA] or receipt["files"] != {"starts.pt": STARTS_SHA}:
        raise ValueError("Invalid start binding")
    panel = torch.load(root/"starts/starts.pt", weights_only=True, map_location="cpu")["fresh"]
    scans = {r["seed"]:r["decisions"] for r in receipt["scan"]}
    if set(panel) != set(range(16)) or set(scans) != set(range(51000, 51006)):
        raise ValueError("Unexpected discovery inventory")
    bank = {seed: [] for seed in scans}
    for source, group in panel.items():
        if len(group) != 3 or sorted({x["seed"] for x in group}) != [x["seed"] for x in group]:
            raise ValueError("Repeated, unordered or incomplete seed cohort")
        for repeat, start in enumerate(group):
            if (start["source"],start["repeat"]) != (source, repeat):
                raise ValueError("Wrong start identity")
            bank[start["seed"]].append(start)
    for seed, group in bank.items():
        lengths = [len(r["prefix"]) for r in group]
        if len(set(lengths)) != len(lengths):
            raise ValueError("Simultaneous distinct first positive winners")
        rng = np.random.default_rng(seed)
        # Match scan_seed's one call per live decision, including sampling dtype and bound.
        actions = [int(rng.integers(5)) for _ in range(max(lengths))]
        if any(actions[:len(r["prefix"])] != r["prefix"] for r in group):
            raise ValueError("Sealed prefixes do not implement the discovery action RNG")
    return bank, scans


def trace_seed(api, evaluator, seed, group):
    anchors = {len(r["prefix"]):r for r in group}
    cap = max(anchors) + HORIZON
    rng = np.random.default_rng(seed)
    observed, actions, checked, seen = [], [], [], set()
    obs, state = api["fresh"](seed)
    before = api["decisions"]()
    terminal = False
    for t in range(cap + 1):
        start = anchors.get(t)
        if start is not None:
            if actions != start["prefix"] or not evaluator._same_signature(start["signature"], api["signature"](obs, state)):
                raise ValueError(f"Native action prefix or full signature mismatch at seed {seed} decision {t}")
        _, core, state = api["encode"](obs, state)
        dg = evaluator.current_core_dg(api["actor"], core)
        winners = evaluator._goal_ids(dg, "winner")
        if len(winners) > 1:
            raise ValueError("Invalid processed positive-argmax DG")
        winner = winners[0] if winners else None
        if start is not None:
            if winner != start["source"] or winner in seen:
                raise ValueError("Sealed source was not the first positive occurrence in this episode")
            checked.append([winner, start["repeat"], t])
        seen.add(winner)
        pos, rot = api["pose"](obs)
        pose = torch.cat([torch.as_tensor(z).reshape(-1).cpu() for z in (pos, rot)])
        if not torch.isfinite(pose).all() or pose.numel() != 6 or not torch.isfinite(dg).all():
            raise ValueError("Invalid pose or DG sample")
        observed.append(dict(winner=winner, dg=dg[0].cpu().tolist(), pose=pose.tolist()))
        if t == cap:
            break
        action = int(rng.integers(api["actor"].action_space.n))
        actions.append(action)
        obs, terminal = api["advance"](action)
        if terminal:
            break
    if len(checked) != len(group) or api["decisions"]() - before != len(actions):
        raise ValueError("Unverified retained start or incorrect decision count")
    return dict(seed=seed, horizon=HORIZON, max_decisions=cap, physical_terminal=bool(terminal),
                actions=actions, observations=observed, checked=checked)


def main():
    if not os.environ.get("SLURM_JOB_ID") or Path.cwd() != RELEASE:
        raise RuntimeError("Use registered NEMO2 workspace Slurm job")
    subprocess.run(["sha256sum","--quiet","-c","files.sha256"],check=True,cwd=RELEASE)
    bank, scans = load_starts(TABLE)
    spec = importlib.util.spec_from_file_location("uniform_frozen_native", TABLE / "worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    engine, plan, report, manifest = worker.environment()
    config = read(TABLE/"loader/config.json")
    if (manifest["source_checkpoint_sha256"] != DONOR_SHA or config["env_frameskip"] != 8
            or plan["config"]["prefix_cap"] != 512 or report["actions"] != 5):
        raise ValueError("Changed native donor, timing or random action space")
    binding = [digest(RELEASE/"files.sha256"), TABLE_SHA, STARTS_RECEIPT_SHA, STARTS_SHA, DONOR_SHA]
    destination = RELEASE/"result"
    with engine.lock(RELEASE,"uniform"):
        if destination.exists():
            engine.authenticated_packet(destination,binding)
            return
        episodes = []
        def callback(api, adapter, evaluator):
            if api["actor"].action_space.n != 5:
                raise ValueError("Uniform action space changed")
            for seed, group in sorted(bank.items()):
                episodes.append(trace_seed(api, evaluator, seed, group))
            engine.gate_state(api,adapter,evaluator,plan)
        engine.native(TABLE,plan,callback)
        if sum(len(ep["checked"]) for ep in episodes) != 48:
            raise ValueError("Require all 48 retained start signatures")
        with engine.packet(destination) as tmp:
            engine.write(tmp/"episodes.json",dict(schema="intrmotiv/sealed-uniform-traces/v1",binding=binding,
                         discovery_decisions=scans,job=os.environ["SLURM_JOB_ID"],node=socket.gethostname(),
                         prefix_checks=48,episodes=episodes))
            engine.write(tmp/"receipt.json",dict(binding=binding,files={"episodes.json": digest(tmp/"episodes.json")}))


if __name__ == "__main__":
    main()
