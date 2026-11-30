"""Seal the analysis-only files, with the unchanged authenticated packet reader in the archive."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

HERE=Path(__file__).resolve().parent


def build(path):
    files={n:(HERE/n).read_bytes() for n in ("analyze.py","run.sh","test_paths.py")}
    files["packet_reader.py"]=(HERE.parents[1]/"physical_audit/score.py").read_bytes()
    sums="".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n,b in sorted(files.items())).encode()
    files["files.sha256"]=sums
    with tarfile.open(path,"w") as tar:
        for n,raw in sorted(files.items()):
            info=tarfile.TarInfo(n)
            info.mode=0o755 if n.endswith(".sh") else 0o644
            info.size=len(raw)
            tar.addfile(info,io.BytesIO(raw))
    return dict(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256(sums).hexdigest())


if __name__=="__main__":
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
