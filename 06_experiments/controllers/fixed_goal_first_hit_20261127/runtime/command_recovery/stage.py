"""Transfer the reviewed hashed payload and return a remote, print-only review."""
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile


def main():
    here = Path(__file__).resolve().parent
    plan = json.loads((here / "plan.json").read_text())
    release = Path(plan["release"])
    if release.parent != Path(plan["reference"]).parent.parent or not release.name.startswith("command_recovery_v2_s"):
        raise ValueError("Unexpected workspace release destination")
    listing = here / "files.sha256"
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as output:
        for line in listing.read_text().splitlines():
            expected, filename = line.split()
            if filename != Path(filename).name or hashlib.sha256((here / filename).read_bytes()).hexdigest() != expected:
                raise ValueError("Staged bytes differ from the reviewed bundle")
            output.add(here / filename, arcname=filename)
        output.add(listing, arcname="files.sha256")
    address = "fr_xl1014@nemo2-login.nemo.uni-freiburg.de"
    ssh = ["ssh", "-F", "/dev/null", "-o", "IdentityAgent=none", "-o", "IdentitiesOnly=yes",
           "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-i", str(Path.home() / ".ssh/id_ed25519_NEMO2_v2"),
           address]
    dest = shlex.quote(str(release))
    verify = hashlib.sha256(listing.read_bytes()).hexdigest()
    remote = f"""set -eu
if test -d {dest}; then
    cd {dest}
    printf '%s  files.sha256\n' {verify} | sha256sum -c --status
else
    tmp=$(mktemp -d {shlex.quote(str(release.parent / (release.name + ".stage-XXXXXX")))})
    cd "$tmp"
    tar -xf -
    printf '%s  files.sha256\n' {verify} | sha256sum -c --status
    sha256sum -c --quiet files.sha256
    mkdir slurm
    mv -T "$tmp" {dest}
    cd {dest}
fi
sha256sum -c --quiet files.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python submit.py
"""
    review = subprocess.check_output(ssh + [remote], input=archive.getvalue())
    json.loads(review)
    (here / "remote_review.json").write_bytes(review)
    print(review.decode(), end="")


if __name__ == "__main__":
    main()
