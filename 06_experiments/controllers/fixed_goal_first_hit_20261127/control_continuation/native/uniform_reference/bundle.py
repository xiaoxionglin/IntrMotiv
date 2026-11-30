"""Build the lightweight, score-independent, print-reviewed NEMO worker release."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

from worker import command

HERE = Path(__file__).resolve().parent


def build(destination):
    data = {f:(HERE/f).read_bytes() for f in ("worker.py", "run.sh", "design.md", "test_worker.py")}
    data["review.json"] = (json.dumps(command(),indent=2)+"\n").encode()
    data["files.sha256"] = "".join(f"{hashlib.sha256(raw).hexdigest()}  {name}\n"
                                   for name,raw in sorted(data.items())).encode()
    with tarfile.open(destination,"w") as tar:
        for name,raw in sorted(data.items()):
            item = tarfile.TarInfo(name)
            item.mode = 0o755 if name.endswith(".sh") else 0o644
            item.size = len(raw)
            tar.addfile(item,io.BytesIO(raw))
    return dict(tar_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                manifest_sha256=hashlib.sha256(data["files.sha256"]).hexdigest(), command=command())


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
