"""Generate frozen off-policy logits for native parity and package one student pilot."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def bundle(replay, source, output):
    sys.path.insert(0, str(source))
    from hpc_runs.first_hit_control.stationary_replay_cli import construct_stationary

    fit = HERE.parent / "fit"
    native = json.loads((fit / "native.json").read_text())
    weights = fit / "decoder_and_final_layer.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != native["students"]["decoder_and_final_layer"]["weights_sha256"]:
        raise ValueError("Frozen trained student bytes differ")
    for name in ("fit.py", "design.md"):
        field = "code_sha256" if name.endswith(".py") else "protocol_sha256"
        if hashlib.sha256((HERE.parent / name).read_bytes()).hexdigest() != native[field]:
            raise ValueError(f"Frozen fit logic or design differs: {name}")
    for relative, expected in native["runtime_sha256"].items():
        if hashlib.sha256((source / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Retained donor arithmetic differs: {relative}")
    meta = json.loads((replay / "metadata.json").read_text())
    for name, expected in native["inputs"].items():
        if hashlib.sha256((replay / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Factual replay differs from training")
    original = torch.load(replay / "decoder_state.pt", weights_only=True, map_location="cpu")
    snapshot = dict(original, eligibility=meta["eligibility"], fit_config={"horizon":1}, gamma=.99)
    model = construct_stationary(snapshot, source).eval()
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
    torch.set_num_threads(1)
    with np.load(replay / "replay.npz") as archive:
        # Fixed, unselected pre-action cores for all requested identities.
        feature_rows = archive["core"][np.linspace(0, meta["decisions"] - 1, 16).astype(int)]
    cores = np.repeat(feature_rows, 16, axis=0)
    commands = np.tile(np.arange(16, dtype=np.int64), len(feature_rows))
    with torch.inference_mode():
        logits = model(torch.from_numpy(cores), torch.from_numpy(commands)).numpy()
    fixture = io.BytesIO()
    np.savez_compressed(fixture, cores=cores, commands=commands, logits=logits)
    data = {name:(HERE / name).read_bytes() for name in ("worker.py", "run.sh", "protocol.md", "schedule.py", "score.py", "test_student_pilot.py")}
    data.update({name:(fit / name).read_bytes() for name in ("native.json", "decoder_and_final_layer.pt")})
    from hpc_runs.first_hit_control import stationary_runtime_adapter
    data["overlay/stationary_runtime_adapter.py"] = Path(stationary_runtime_adapter.__file__).read_bytes()
    data["parity.npz"] = fixture.getvalue()
    data["files.sha256"] = "".join(hashlib.sha256(b).hexdigest() + "  " + k + "\n" for k,b in sorted(data.items())).encode()
    with tarfile.open(output,"w") as tar:
        for name, content in data.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(content), 0o755 if name == "run.sh" else 0o644
            tar.addfile(info, io.BytesIO(content))
    return dict(fit_report_sha256=hashlib.sha256(data["native.json"]).hexdigest(),
                fixture_sha256=hashlib.sha256(data["parity.npz"]).hexdigest(),
                listing_sha256=hashlib.sha256(data["files.sha256"]).hexdigest(),
                archive_sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    p.add_argument("runtime", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(json.dumps(bundle(a.replay, a.runtime, a.output), indent=2))
