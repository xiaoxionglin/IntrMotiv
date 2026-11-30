"""Package the pinned training and native evaluation artifacts for NEMO2."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
RELEASE = "/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/action_model_native_20261130_r1"


def bundle(output):
    study = HERE.parents[1]
    repo = next(p for p in HERE.parents if (p / "hpc_runs/first_hit_control").is_dir())
    fitted = HERE.parent / "randomized_native"
    data = {f: (HERE / f).read_bytes() for f in ("worker.py", "run.sh", "submit.py", "metrics.py", "protocol.md")}
    data.update({f: (fitted / f).read_bytes() for f in ("policy.npz", "report.json")})
    for name in ("randomized_action_probe.py", "randomized_action_adapter.py"):
        data["overlay/" + name] = (repo / "hpc_runs/first_hit_control" / name).read_bytes()
    data["test_randomized_action_adapter.py"] = (repo / "hpc_runs/test_randomized_action_adapter.py").read_bytes()
    records = json.loads((study / "runtime/full_original_results/recovered_source_union.json").read_text())
    starts = [{k: r[k] for k in ("directory", "source_ids", "matched_starts_sha256")}
              for r in records["unchanged_control_receipts"] + records["input_receipts"]]
    data["historical.json"] = json.dumps(starts, indent=2).encode()
    data["files.sha256"] = "".join(hashlib.sha256(b).hexdigest() + "  " + n + "\n"
                                   for n, b in sorted(data.items())).encode()
    with tarfile.open(output, "w") as tar:
        for name, raw in sorted(data.items()):
            info = tarfile.TarInfo(name)
            info.mode = 0o755 if name.endswith(".sh") else 0o644
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    return hashlib.sha256(data["files.sha256"]).hexdigest()


if __name__ == "__main__":
    print(bundle(sys.argv[1]))
