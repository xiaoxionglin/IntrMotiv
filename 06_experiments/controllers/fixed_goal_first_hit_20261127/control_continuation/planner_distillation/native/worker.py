"""Separate native student intervention on two already frozen histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TEACHER = HERE.parent / "action_model_native_20261130_r1"
NAME = "decoder_and_final_layer.pt"


def module_from_file(name, path):
    spec = util.spec_from_file_location(name, path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def student(actor, replay, meta, fitted, root):
    from hpc_runs.first_hit_control.stationary_runtime_adapter import StationaryFirstHitAdapter
    from hpc_runs.first_hit_control.support_analysis import file_hash

    for name, checksum in fitted["runtime_sha256"].items():
        if file_hash(root / name) != checksum:
            raise ValueError(f"Decoder runtime differs from distillation training: {name}")
    for name, checksum in fitted["inputs"].items():
        if file_hash(replay / name) != checksum:
            raise ValueError(f"Distillation replay input differs: {name}")
    source = torch.load(replay / "decoder_state.pt", weights_only=True, map_location="cpu")
    cfg = SimpleNamespace(**source["decoder_config"])
    layout = meta["layout"]
    decoder = type(actor.decoder)(cfg, layout["width"])
    head = type(actor.action_parameterization)(cfg, decoder.get_out_size(), actor.action_space)
    policy = StationaryFirstHitAdapter(decoder, head, meta["eligibility"], 1, source_root=root, gamma=.99)
    if (sum(p.numel() for p in policy.parameters()) != sum(p.numel() for layer in
            (actor.decoder, actor.action_parameterization) for p in layer.parameters())):
        raise ValueError("Student architecture differs from donor readout")
    policy.load_state_dict(torch.load(HERE / NAME, map_location="cpu", weights_only=True), strict=True)
    policy.eval().requires_grad_(False)
    # Independent execution parity on fixed factual pre-action cores and requested goals.
    with np.load(HERE / "parity.npz") as fixture, torch.inference_mode():
        actual = policy(torch.from_numpy(fixture["cores"]), torch.from_numpy(fixture["commands"])).numpy()
        expected = fixture["logits"]
        if not np.allclose(actual, expected, atol=1e-5, rtol=1e-5) or not np.array_equal(actual.argmax(1), expected.argmax(1)):
            raise ValueError("Native readout logits or selected actions differ from the trained student")
    return policy


def group(source, begin):
    previous = module_from_file("sealed_table_worker", TEACHER / "worker.py")
    subprocess.run(["sha256sum", "-c", "--quiet", "files.sha256"], cwd=HERE, check=True)
    if previous.digest(TEACHER / "files.sha256") != "178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576":
        raise ValueError("Native table runner release changed")
    engine, plan, _, _ = previous.environment()
    import hpc_runs.first_hit_control as package
    package.__path__.insert(0, str(HERE / "overlay"))
    fitted = previous.read(HERE / "native.json")
    weights = previous.digest(HERE / NAME)
    if (weights != fitted["students"]["decoder_and_final_layer"]["weights_sha256"] or
            fitted["teacher_sha256"] != previous.digest(TEACHER / "policy.npz")):
        raise ValueError("Student weights or teacher differ from frozen fit")
    sealed = TEACHER / "starts"
    engine.authenticated_packet(sealed, [previous.digest(TEACHER / "files.sha256")])
    signature = previous.digest(sealed / "receipt.json")
    starts = torch.load(sealed / "starts.pt", weights_only=True, map_location="cpu")["fresh"][source]
    root = Path(plan["source_root"])
    replay = previous.BASE / "main_r1/replay"
    meta = previous.read(replay / "metadata.json")
    with engine.lock(HERE, f"{source}_{begin}"):
        packets = {}
        for command in range(begin, begin + 8):
            path = HERE / "packets/fresh" / f"s{source}_r0" / "distilled" / str(command)
            binding = [signature, weights, "fresh", source, 0, "distilled", command]
            if path.exists():
                engine.authenticated_packet(path, binding)
            else:
                packets[command] = path, binding
        if not packets:
            return
        def callback(api, original, evaluator):
            model = student(api["actor"], replay, meta, fitted, root) if starts else None
            for command, (path, binding) in packets.items():
                if starts:
                    start = starts[0]
                    before = api["decisions"]()
                    rows = evaluator.execute_trial(api, model, policy="first_hit", start=start, command=command,
                                                   targets=previous.GOALS, horizon=256)
                    count = api["decisions"]() - before
                    own = next(r for r in rows if r["commanded"])
                    if len(rows) != 16 or count != len(start["prefix"]) + own["elapsed"]:
                        raise ValueError("Native command row or step count differs")
                    engine.gate_state(api, original, evaluator, plan)
                else:
                    count = 0
                    rows = engine.missing_rows((source, 0, "distilled", command), previous.GOALS)
                for row in rows:
                    row.update(policy="distilled", cohort="fresh")
                    if row.get("trajectory_id"):
                        row["trajectory_id"] = "fresh:distilled:" + row["trajectory_id"]
                with engine.packet(path) as tmp:
                    (tmp / "trials.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
                    engine.write(tmp / "receipt.json", dict(binding=binding, decisions=count,
                                  files={"trials.jsonl":previous.digest(tmp / "trials.jsonl")}))
        if starts:
            engine.native(TEACHER, plan, callback)
        else:
            callback(None, None, None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=int, choices=(0,8))
    p.add_argument("--first", type=int, choices=(0,8))
    args = p.parse_args()
    if args.first is None:
        def child(first):
            subprocess.run([sys.executable, __file__, str(args.source), "--first", str(first)], check=True)
        with ThreadPoolExecutor(max_workers=2) as children:
            list(children.map(child, (0,8)))
    else:
        group(args.source, args.first)
