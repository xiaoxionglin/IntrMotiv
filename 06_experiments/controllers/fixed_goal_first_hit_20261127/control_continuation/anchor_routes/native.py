"""Calibrate on allocated DMLab nodes, freeze the library, then issue native commands."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

from memory import fingerprint
from routes import Anchor, Replay


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "independent_planner_64_20261130_r1"
BLOCKS = range(48, 64)


def build_bank(engine, table, signature, *, root=HERE, anchor_type=Anchor):
    bank = {}
    hashes = []
    for block in BLOCKS:
        packet = root / "anchors" / str(block)
        start = OLD / f"block_{block:02}/starts/receipt.json"
        engine.authenticated_packet(packet, [signature, table.digest(start), block])
        hashes.append(table.digest(packet / "tapes.npz"))
        with np.load(packet / "tapes.npz") as arrays:
            origin = bytes(arrays["origin"])
            if origin in bank:
                raise ValueError("Duplicate observable origins across calibration starts")
            anchor = anchor_type(int(arrays["source"]))
            for index in range(len(arrays["lengths"])):
                if arrays["lengths"][index]:
                    anchor.observe(arrays[f"a{index}"], arrays[f"w{index}"])
            bank[origin] = anchor
    return bank, hashes


def run(mode, block, goals, *, bank_root=None, anchor_type=Anchor):
    if block not in BLOCKS:
        raise ValueError("Unexpected calibration or evaluation start")
    spec = importlib.util.spec_from_file_location("independent_worker", OLD / "worker.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    parent = OLD / f"block_{block:02}" / "starts"
    old.HERE = HERE / "shards" / f"{mode}_{block}_{goals[0] if goals else 0}"
    old.HERE.mkdir(parents=True, exist_ok=True)
    table = old.load(block)
    engine, plan, report, _ = table.environment()
    engine.authenticated_packet(parent, [old.SIGNED])
    start = torch.load(parent / "starts.pt", map_location="cpu", weights_only=True)["fresh"][block % 16][0]
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable, state_codes
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    signature = table.digest(HERE / "release.sha256")
    binding = [signature, table.digest(parent / "receipt.json"), block]

    def observe(core):
        x = core.detach().cpu().numpy()
        winner, _ = state_codes(x, 16, 71)
        return fingerprint(x[0, :1149]), int(winner[0])

    def collect(api, adapter, evaluator):
        dest = HERE / "anchors" / str(block)
        if not dest.exists():
            anchor = Anchor(block % 16)
            origin = None
            before = api["decisions"]()
            data = {}
            lengths, terminals = [], []
            for t in range(12):
                rng = np.random.default_rng(261201 + 100 * block + t)
                obs, rec = api["replay"](start["seed"], start["prefix"])
                if not evaluator._same_signature(start["signature"], api["signature"](obs, rec)):
                    raise ValueError("Calibration start mismatch")
                _, core, rec = api["encode"](obs, rec, 0)
                key, source = observe(core)
                if source != anchor.source or (origin is not None and key != origin):
                    raise ValueError("Unstable calibration origin")
                origin = key
                actions, winners = [], []
                done = False
                for step in range(256):
                    if t % 2 == 0 or step == 0 or rng.random() < .25:
                        action = int(rng.integers(5))
                    obs, done = api["advance"](action)
                    if done:
                        break
                    _, core, rec = api["encode"](obs, rec, 0)
                    x = core.detach().cpu().numpy()
                    w, _ = state_codes(x, 16, 71)
                    actions.append(action)
                    winners.append(int(w[0]))
                if actions:
                    anchor.observe(actions, winners)
                data[f"a{t}"] = np.asarray(actions, dtype=np.int16)
                data[f"w{t}"] = np.asarray(winners, dtype=np.int16)
                lengths.append(len(actions))
                terminals.append(bool(done))
                if len(lengths) >= 4 and not anchor.missing:
                    break
            decisions = api["decisions"]() - before
            if decisions != len(start["prefix"]) * len(lengths) + sum(lengths) + sum(terminals):
                raise ValueError("Calibration interaction accounting differs")
            engine.gate_state(api, adapter, evaluator, plan)
            with engine.packet(dest) as tmp:
                np.savez_compressed(tmp/"tapes.npz", origin=np.frombuffer(origin,dtype=np.uint8),
                                    source=anchor.source, lengths=lengths, **data)
                engine.write(tmp/"coverage.json", dict(source=anchor.source, missing=anchor.missing,
                             lengths=lengths, unknown_terminals=terminals, decisions_including_prefix=decisions,
                             seed=start["seed"], prefix=len(start["prefix"])))
                engine.write(tmp/"receipt.json", dict(binding=binding, files={
                    n:table.digest(tmp/n) for n in ("tapes.npz","coverage.json")}))
        engine.authenticated_packet(dest, binding)

    def evaluate(api, adapter, evaluator):
        root = HERE if bank_root is None else bank_root
        bank, hashes = build_bank(engine, table, table.digest(root/"release.sha256"),
                                  root=root, anchor_type=anchor_type)
        replay = Replay(bank, blind=mode == "blind")
        class Acting(ActionTable):
            def forward(self, core, commands, remaining):
                key, winner = observe(core)
                action = replay.choose(key, winner, int(commands.item()))
                result = core.new_zeros((1,5))
                result[0,action] = 1
                return result
        with np.load(table.WORK / "policy.npz") as d:
            shape_reference = np.zeros_like(d["planned_action"])
        acting = Acting(shape_reference, GoalLayout(**report["layout"]), report["expanded"], 5).eval()
        for g in goals:
            dest = HERE/"results"/f"{block}_{mode}_{g}"
            seal = [*binding, hashes, mode, g]
            if not dest.exists():
                replay.begin()
                before = api["decisions"]()
                rows = evaluator.execute_trial(api, acting, policy="first_hit", start=start, command=g,
                                               targets=list(range(16)), horizon=256)
                rows.sort(key=lambda r:r["target"])
                own = rows[g]
                if (not own["exact_start_verified"] or own["source"] != block%16 or
                    [r["target"] for r in rows] != list(range(16)) or
                    api["decisions"]()-before != len(start["prefix"])+own["elapsed"]):
                    raise ValueError("Incomplete matched query")
                engine.gate_state(api, adapter, evaluator, plan)
                compact = dict(block=block,source=own["source"],seed=start["seed"],policy=mode,command=g,
                               issued=True,elapsed=own["elapsed"],censored=own["censored"],
                               times=[r["hit_time"] for r in rows], exact_steps=replay.executed,
                               supported=replay.supported,diverged=replay.diverged)
                with engine.packet(dest) as tmp:
                    engine.write(tmp/"compact.json",compact)
                    engine.write(tmp/"trajectory.json",own)
                    engine.write(tmp/"receipt.json",dict(binding=seal,files={
                        n:table.digest(tmp/n) for n in ("compact.json","trajectory.json")}))
            engine.authenticated_packet(dest,seal)
    with engine.lock(table.WORK, "anchor"):
        engine.native(table.WORK, plan, collect if mode=="collect" else evaluate)

if __name__ == "__main__":
    run(sys.argv[1],int(sys.argv[2]),list(map(int,sys.argv[3:])))
